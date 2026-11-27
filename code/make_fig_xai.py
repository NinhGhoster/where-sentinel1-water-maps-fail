"""Figure 2: input-gradient saliency overlays, foundation vs random-init control."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
d = torch.load("results/xai_examples.pt", map_location="cpu")
found, ctrl = d["foundation"], d["control"]
n = min(4, len(found))
def norm(a): a = a - a.min(); return a / (a.max() + 1e-8)
fig, ax = plt.subplots(n, 4, figsize=(9.5, 2.4 * n))
ct = ["S1 (VV)", "GT water", "Foundation saliency", "Control saliency"]
for r in range(n):
    xf, mf, sf = found[r]; _, _, sc = ctrl[r]
    ax[r,0].imshow(xf[0].numpy(), cmap="gray"); ax[r,1].imshow(mf[0].numpy(), cmap="Blues")
    ax[r,2].imshow(norm(sf[0].numpy()), cmap="hot"); ax[r,3].imshow(norm(sc[0].numpy()), cmap="hot")
    for c in range(4):
        ax[r,c].set_xticks([]); ax[r,c].set_yticks([])
        if r == 0: ax[r,c].set_title(ct[c], fontsize=10)
plt.tight_layout(); plt.savefig("results/fig_xai_saliency.png", dpi=160); print("saved fig_xai_saliency.png")
