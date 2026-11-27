"""
ECCT training with timing offset: single network that compensates and decodes.
"""
import argparse, random, os, time, logging, math
from datetime import datetime
import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from Codes import *            # bin_to_sign, sign_to_bin, EbN0_to_std, Get_Generator_and_Parity
from Model_time import ECC_Transformer


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


########################## channel ##########################

def rc_pulse(t, beta):
    """Raised-cosine pulse, with the removable singularity at |t| = 1/(2*beta) handled."""
    den = 1 - (2 * beta * t) ** 2
    near = den.abs() < 1e-4
    safe_den = torch.where(near, torch.ones_like(den), den)
    val = torch.sinc(t) * torch.cos(math.pi * beta * t) / safe_den
    sing = torch.full_like(t, (math.pi / 4) * float(np.sinc(1 / (2 * beta))))
    return torch.where(near, sing, val)


def tri_pulse(t):
    return (1 - t.abs()).clamp(min=0)


def apply_timing_offset(s, tau, pulse='tri', beta=0.35, K=1):
    """s: (B, n) symbols in {+1,-1}; tau: (B, 1) offset in symbol periods.
    y[i] = sum_{k=-K..K} p(tau - k) * s[i+k]; neighbors outside the frame are random."""
    B, n = s.shape
    pad = torch.randint(0, 2, (B, 2 * K), device=s.device).float() * 2 - 1
    sp = torch.cat([pad[:, :K], s, pad[:, K:]], dim=1)
    y = torch.zeros_like(s)
    for k in range(-K, K + 1):
        p = tri_pulse(tau - k) if pulse == 'tri' else rc_pulse(tau - k, beta)
        y = y + p * sp[:, K + k: K + k + n]
    return y


class BatchSampler:
    """Generates whole batches directly on the target device."""
    def __init__(self, code, device, pulse='tri', beta=0.35, isi_k=1):
        self.n, self.k, self.device = code.n, code.k, device
        self.pulse, self.beta, self.isi_k = pulse, beta, isi_k
        self.G = code.generator_matrix.t().float().to(device)    # (k, n)

    @torch.no_grad()
    def __call__(self, batch, sigmas, zero_cw, tau_max=0.0, tau_fixed=None):
        dev = self.device
        if zero_cw:
            x = torch.zeros(batch, self.n, device=dev)
        else:
            m = torch.randint(0, 2, (batch, self.k), device=dev).float()
            x = torch.remainder(m @ self.G, 2)
        s = bin_to_sign(x)

        tau = torch.zeros(batch, 1, device=dev)
        if tau_fixed is not None:
            tau = torch.full((batch, 1), float(tau_fixed), device=dev)
        elif tau_max > 0:
            tau = (torch.rand(batch, 1, device=dev) * 2 - 1) * tau_max
        if tau_fixed is not None or tau_max > 0:
            s = apply_timing_offset(s, tau, self.pulse, self.beta, self.isi_k)

        sig = sigmas[torch.randint(len(sigmas), (batch, 1), device=dev)]
        y = s + torch.randn(batch, self.n, device=dev) * sig
        return x, y, tau


########################## train / test ##########################

def train(model, sampler, sigmas, optimizer, epoch, LR, args, device):
    model.train()
    steps = args.steps_per_epoch
    # teacher forcing of the offset direction, decayed linearly to 0 at 80% of training
    tf = args.tf_prob * max(0.0, 1 - epoch / max(1, int(0.8 * args.epochs)))
    # all-zero codeword is only valid when there is no offset (symmetric channel)
    zero_cw = (args.tau_max == 0 and args.tau_train is None)
    cum = torch.zeros(4, device=device)                 # loss, ber, fer, samples
    t = time.time()
    for step in range(steps):
        x, y, tau = sampler(args.batch_size, sigmas, zero_cw, args.tau_max, args.tau_train)
        z_pred, y_eq, aux = model(y, tau_sign=torch.sign(tau), tf_prob=tf)
        loss, x_pred = model.loss(z_pred, y_eq, x, aux=aux, tau=tau,
                                  w_aux=args.w_aux, w_tau=args.w_tau)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            bs = x.shape[0]
            wrong = x_pred != x
            cum += torch.stack([loss.detach() * bs,
                                wrong.float().mean() * bs,
                                wrong.any(1).float().mean() * bs,
                                torch.tensor(float(bs), device=device)])
        if (step + 1) % 500 == 0 or step == steps - 1:
            l, b, f, n = cum.tolist()
            logging.info(f'Training epoch {epoch}, Batch {step+1}/{steps}: LR={LR:.2e}, tf={tf:.2f}, '
                         f'Loss={l/n:.2e} BER={b/n:.2e} FER={f/n:.2e}')
        if args.sleep > 0:
            time.sleep(args.sleep)
    l, b, f, n = cum.tolist()
    logging.info(f'Epoch {epoch} Train Time {time.time() - t:.1f}s\n')
    return l / n, b / n, f / n


@torch.no_grad()
def test(model, sampler, std_test, EbNo_range_test, args, device, min_FER=100):
    model.eval()
    t = time.time()
    loss_l, ber_l, fer_l, count_l = [], [], [], []
    for ebno, std in zip(EbNo_range_test, std_test):
        sig = torch.tensor([std], device=device, dtype=torch.float32)
        acc = torch.zeros(4, device=device)             # loss, ber, frame-error count, samples
        while True:
            x, y, _ = sampler(args.test_batch_size, sig, zero_cw=False,
                              tau_max=args.tau_max, tau_fixed=args.tau_test)
            z_pred, y_eq, _ = model(y)                  # no teacher forcing at test
            loss, x_pred = model.loss(z_pred, y_eq, x)
            bs = x.shape[0]
            wrong = x_pred != x
            acc += torch.stack([loss * bs, wrong.float().mean() * bs,
                                wrong.any(1).float().sum(),
                                torch.tensor(float(bs), device=device)])
            l, b, f, n = acc.tolist()
            if (min_FER > 0 and f > min_FER and n > args.min_test_samples) or n >= args.max_test_samples:
                break
        loss_l.append(l / n); ber_l.append(b / n); fer_l.append(f / n); count_l.append(n)
        print(f'Test EbN0={ebno}, BER={ber_l[-1]:.2e}')
    fmt = lambda name, vals: logging.info(
        name + ' ' + ' '.join(f'{e}: {v:.2e}' for e, v in zip(EbNo_range_test, vals)))
    fmt('\nTest Loss', loss_l); fmt('Test FER', fer_l); fmt('Test BER', ber_l)
    fmt('Test -ln(BER)', [-np.log(max(v, 1e-12)) for v in ber_l])
    logging.info(f'# of testing samples: {count_l}\n Test Time {time.time()-t:.1f} s\n')
    return loss_l, ber_l, fer_l


def main(args):
    code = args.code
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ECC_Transformer(args, dropout=0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    logging.info(model)
    logging.info(f'# of Parameters: {sum(p.numel() for p in model.parameters())}')
    logging.info(f'Device={device} pulse={args.pulse} beta={args.beta} tau_max={args.tau_max} '
                 f'tau_train={args.tau_train} tau_test={args.tau_test}')

    EbNo_range_test, EbNo_range_train = range(4, 7), range(2, 8)
    rate = code.k / code.n
    std_train = torch.tensor([EbN0_to_std(i, rate) for i in EbNo_range_train],
                             device=device, dtype=torch.float32)
    std_test = [EbN0_to_std(i, rate) for i in EbNo_range_test]
    sampler = BatchSampler(code, device, args.pulse, args.beta, args.isi_k)

    best_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        loss, ber, fer = train(model, sampler, std_train, optimizer, epoch,
                               scheduler.get_last_lr()[0], args, device)
        scheduler.step()
        if loss < best_loss:
            best_loss = loss
            torch.save(model.state_dict(), os.path.join(args.path, 'best_model.pt'))
        if epoch % args.test_every == 0 or epoch in (1, args.epochs):
            test(model, sampler, std_test, EbNo_range_test, args, device)
            if device.type == 'cuda':
                torch.cuda.empty_cache()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='PyTorch ECCT + timing offset')
    p.add_argument('--epochs', type=int, default=1000)
    p.add_argument('--steps_per_epoch', type=int, default=1000)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--gpus', type=str, default='0')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--test_batch_size', type=int, default=64)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out_dir', type=str, default='./Results_ECCT')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--sleep', type=float, default=0.0, help='seconds to sleep per step (throttle)')
    p.add_argument('--test_every', type=int, default=100)
    p.add_argument('--min_test_samples', type=float, default=1e5)
    p.add_argument('--max_test_samples', type=float, default=1e7)
    # channel
    p.add_argument('--tau_max', type=float, default=0.25, help='tau ~ U[-tau_max, tau_max]; 0 = no offset')
    p.add_argument('--tau_train', type=float, default=None, help='fixed tau in training')
    p.add_argument('--tau_test', type=float, default=None, help='fixed tau in testing')
    p.add_argument('--pulse', type=str, default='rc', choices=['tri', 'rc'])
    p.add_argument('--beta', type=float, default=0.35, help='RC roll-off (pulse=rc)')
    p.add_argument('--isi_k', type=int, default=5, help='ISI neighbors per side (use 3 for rc)')
    # front end
    p.add_argument('--K', type=int, default=5, help='equalizer taps per side')
    p.add_argument('--tau_comp_max', type=float, default=0.5)
    p.add_argument('--tf_prob', type=float, default=0.5, help='teacher-forcing prob of tau direction')
    p.add_argument('--w_aux', type=float, default=1.0)
    p.add_argument('--w_tau', type=float, default=0.1)
    # code
    p.add_argument('--code_type', type=str, default='CCSDS',
                   choices=['BCH', 'POLAR', 'LDPC', 'CCSDS', 'MACKAY'])
    p.add_argument('--code_k', type=int, default=64)
    p.add_argument('--code_n', type=int, default=128)
    p.add_argument('--standardize', action='store_true')
    # model
    p.add_argument('--N_dec', type=int, default=6)
    p.add_argument('--d_model', type=int, default=32)
    p.add_argument('--h', type=int, default=8)
    args = p.parse_args()

    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
    set_seed(args.seed)
    torch.set_num_threads(args.threads)

    class Code: pass
    code = Code()
    code.k, code.n, code.code_type = args.code_k, args.code_n, args.code_type
    G, H = Get_Generator_and_Parity(code, standard_form=args.standardize)
    code.generator_matrix = torch.from_numpy(G).transpose(0, 1).long()
    code.pc_matrix = torch.from_numpy(H).long()
    args.code = code

    args.path = os.path.join(args.out_dir,
                             'Only_decoding_time' + datetime.now().strftime('%d_%m_%Y_%H_%M_%S'))
    os.makedirs(args.path, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(message)s',
                        handlers=[logging.FileHandler(os.path.join(args.path, 'logging.txt')),
                                  logging.StreamHandler()])
    logging.info(f'Path to model/logs: {args.path}')
    logging.info(args)
    main(args)