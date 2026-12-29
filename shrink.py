"""Shrink a small AI model two ways and measure what is lost.
   python shrink.py --method round   --bits 2     every number is rounded on its own
   python shrink.py --method trellis --bits 2     numbers are coded as one path (our own mini trellis)
   python shrink.py --method none                 the original, for comparison
Our own teaching code. The mini trellis shows the idea behind trellis formats; it is NOT the FITQ tool."""
import argparse, json, math, time
from pathlib import Path
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
RING = 256                      # numbers on one trellis path
MEMORY = 8                      # the decoder looks at the last 8 bits, so neighbors share bits
HERE = Path(__file__).parent


def hadamard(n, dev):           # a mixing matrix: spreads one huge number over its neighbors
    H = torch.ones(1, 1, device=dev)
    while H.shape[0] < n: H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / math.sqrt(n)


def round_each(x, bits):        # x: [paths, RING], about normal with size 1. Best evenly spaced grid.
    n = 2 ** bits; half = (n - 1) / 2; best, out = None, None
    for step in torch.linspace(0.2, 2.6, 49).tolist() if bits < 4 else torch.linspace(0.01, 0.6, 60).tolist():
        q = ((x / step + half).round().clamp(0, n - 1) - half) * step
        e = ((q - x) ** 2).mean().item()
        if best is None or e < best: best, out = e, q
    return out


def codebook(dev):              # 256 levels, shuffled: every 8-bit window means one level
    p = (torch.arange(2 ** MEMORY) + 0.5) / 2 ** MEMORY
    levels = math.sqrt(2) * torch.erfinv(2 * p - 1)
    return levels[torch.randperm(len(p), generator=torch.Generator().manual_seed(7))].to(dev)


def trellis(x, bits, C):        # find the best whole path (Viterbi search), then read the numbers back
    S, B, n = len(C), 2 ** bits, x.shape[0]; G = S // B
    cost = (x[:, :1] - C[None]) ** 2; back = []
    for t in range(1, x.shape[1]):
        c, arg = cost.view(n, B, G).min(1)                    # B old paths meet here: keep only the best one
        back.append(arg.to(torch.uint8))
        cost = c.repeat_interleave(B, 1) + (x[:, t:t + 1] - C[None]) ** 2   # every survivor can go B ways
    s = cost.argmin(-1); path = [s]
    for arg in reversed(back):                                # walk back along the winning path
        g = s >> bits; s = g + (arg.gather(1, g[:, None])[:, 0].long() << (MEMORY - bits)); path.append(s)
    return C[torch.stack(path[::-1], 1)]


@torch.no_grad()
def shrink(W, method, bits, C):
    n, k = W.shape; H = hadamard(128, W.device); g = torch.Generator().manual_seed(1)
    sign = (torch.randint(0, 2, (k,), generator=g) * 2 - 1).to(W)
    X = ((W * sign).view(n, k // 128, 128) @ H).reshape(n, k)             # mix, the same for both methods
    size = X.pow(2).mean(1, keepdim=True).sqrt(); X = X / size            # one size per row, the same for both
    flat = X.reshape(-1); pad = (-len(flat)) % RING; paths = F.pad(flat, (0, pad)).view(-1, RING)
    out = [round_each(paths, bits)] if method == "round" else [trellis(p, bits, C) for p in paths.split(4096)]
    Q = torch.cat(out).reshape(-1)[:len(flat)].view(n, k); Q = Q * (X * Q).sum(1, keepdim=True) / Q.pow(2).sum(1, keepdim=True)
    err = ((Q - X) ** 2).mean().item()
    return ((Q * size).view(n, k // 128, 128) @ H.T).reshape(n, k) * sign, err


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--method", default="none"); ap.add_argument("--bits", type=int, default=16)
    ap.add_argument("--layers", type=int, default=0, help="only the first n layers (timing check)"); ap.add_argument("--windows", type=int, default=16); a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL); ref = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval()
    import copy; m = copy.deepcopy(ref); C = codebook(dev); t0 = time.time(); errs = []; count = 0
    if a.method != "none":
        for name, mod in m.named_modules():
            if isinstance(mod, torch.nn.Linear) and "lm_head" not in name and (not a.layers or int(name.split(".")[2]) < a.layers):
                W, e = shrink(mod.weight.data.float(), a.method, a.bits, C); mod.weight.data = W; errs.append(e * W.numel()); count += W.numel()
    secs = time.time() - t0
    ids = tok((HERE / "sherlock.txt").read_text()[20000:420000], return_tensors="pt").input_ids[0]
    kl = same = nll = n = 0
    for i in range(a.windows):
        x = ids[i * 1024:(i + 1) * 1024][None].to(dev); p = ref(x).logits[0, :-1].float().log_softmax(-1); q = m(x).logits[0, :-1].float().log_softmax(-1)
        kl += (p.exp() * (p - q)).sum(-1).sum().item(); same += (p.argmax(-1) == q.argmax(-1)).sum().item(); nll -= q.gather(1, x[0, 1:, None]).sum().item(); n += 1023
    r = dict(method=a.method, bits=a.bits, error=round(sum(errs) / count, 4) if count else 0, same_next_word=round(100 * same / n, 1), kl=round(kl / n, 4), perplexity=round(math.exp(nll / n), 2), shrunk_numbers=count, seconds=round(secs, 1), answers={})
    for qn in ["What is the capital of France? Answer in one sentence.", "Explain in two sentences why the sky is blue.", "Emma has 3 apples and buys 2 more. How many apples does she have?"]:
        t = tok.apply_chat_template([{"role": "user", "content": qn}], add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
        o = m.generate(**t, max_new_tokens=70, do_sample=False, temperature=None, top_p=None, top_k=None); r["answers"][qn] = tok.decode(o[0, t["input_ids"].shape[1]:], skip_special_tokens=True)
    if not a.layers: (HERE / f"results/{a.method}-{a.bits}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


main()
