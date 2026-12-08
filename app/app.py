%%writefile /content/MAE-VAE-DDPM-RAG/app/app.py
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import gradio as gr
from PIL import Image
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path("/content/MAE-VAE-DDPM-RAG")
sys.path.insert(0, str(ROOT / "starter"))
sys.path.insert(0, str(ROOT / "part_d_rag"))

HF_REPO = "Musfirah-umar/MAE-VAE-DDPM-RAG"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NOTICE = "For educational use only. Not medical advice."


def get_file(local_rel, hf_path):
    p = ROOT / local_rel
    return str(p) if p.exists() else hf_hub_download(HF_REPO, hf_path)


def load_ckpt(path):
    try:
        return torch.load(path, map_location=DEVICE, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=DEVICE)


def to_pil(a, scale=4):
    a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(a).resize((a.shape[1] * scale, a.shape[0] * scale), Image.NEAREST)


# ------------------------------------------------ MAE (partner's tab, not wired yet)
def mae_predict(tile_index):
    return None, None, None, "MAE tab not wired up yet."


# ------------------------------------------------ VAE (same layers as Part B)
class VAE(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.enc_conv = nn.Sequential(nn.Conv2d(1, 32, 4, stride=2, padding=1), nn.ReLU(),
                                      nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(), nn.Flatten())
        self.fc_mu = nn.Linear(64 * 7 * 7, d)
        self.fc_logvar = nn.Linear(64 * 7 * 7, d)
        self.dec_fc = nn.Linear(d, 64 * 7 * 7)
        self.dec_conv = nn.Sequential(nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
                                      nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1))

    def encode(self, x):
        h = self.enc_conv(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z):
        return self.dec_conv(self.dec_fc(z).view(-1, 64, 7, 7))


_vae = {}


def vae_model():
    if "m" not in _vae:
        m = VAE(16)
        sd = load_ckpt(get_file("results/vae.pt", "vae/vae.pt"))
        m.load_state_dict(sd["model"] if isinstance(sd, dict) and "model" in sd else sd)
        _vae["m"] = m.cpu().eval()
    return _vae["m"]


def uhat_test():
    if "x" not in _vae:
        from uhat import load_uhat_characters
        root = str(ROOT / "starter" / "data" / "uhat")
        _, _, names = load_uhat_characters(root=root, split="train")
        x, l, _ = load_uhat_characters(root=root, split="test", class_names=names)
        _vae.update(x=x, l=l, names=names)
    return _vae["x"], _vae["l"], _vae["names"]


def vae_random():
    try:
        with torch.no_grad():
            imgs = torch.sigmoid(vae_model().decode(torch.randn(16, 16)))
        return [to_pil(im[0].numpy()) for im in imgs]
    except Exception as e:
        raise gr.Error(f"VAE failed: {e}")


def vae_morph(name_a, name_b, alpha):
    if not name_a or not name_b:
        return None, None, None
    try:
        x, l, names = uhat_test()
        xa = x[(l == names.index(name_a)).nonzero()[0]]
        xb = x[(l == names.index(name_b)).nonzero()[0]]
        with torch.no_grad():
            mu_a, _ = vae_model().encode(xa)
            mu_b, _ = vae_model().encode(xb)
            out = torch.sigmoid(vae_model().decode((1 - alpha) * mu_a + alpha * mu_b))
        return to_pil(xa[0, 0].numpy()), to_pil(out[0, 0].numpy()), to_pil(xb[0, 0].numpy())
    except Exception as e:
        raise gr.Error(f"VAE morph failed: {e}")


# ------------------------------------------------ Diffusion (Part C)
_ddpm = {}


def ddpm_model():
    if "u" not in _ddpm:
        from diffusers import UNet2DModel
        unet = UNet2DModel(
            sample_size=28, in_channels=1, out_channels=1, layers_per_block=2,
            block_out_channels=(32, 64, 128),
            down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
            num_class_embeds=40)
        ck = load_ckpt(get_file("results/part_c_ddpm.pt", "ddpm/part_c_ddpm.pt"))
        unet.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
        _ddpm["u"] = unet.to(DEVICE).eval()
    return _ddpm["u"]


@torch.no_grad()
def ddpm_generate(char_id, progress=gr.Progress()):
    try:
        unet = ddpm_model()
        T = 1000
        betas = torch.linspace(1e-4, 0.02, T, device=DEVICE)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)
        y = torch.full((8,), int(char_id), dtype=torch.long, device=DEVICE)
        x = torch.randn(8, 1, 28, 28, device=DEVICE)
        for t in range(T - 1, -1, -1):
            tb = torch.full((8,), t, dtype=torch.long, device=DEVICE)
            eps = unet(x, tb, class_labels=y).sample
            mean = (x - betas[t] / torch.sqrt(1.0 - abar[t]) * eps) / torch.sqrt(alphas[t])
            x = mean + torch.sqrt(betas[t]) * torch.randn_like(x) if t > 0 else mean
            if t % 50 == 0:
                progress((T - t) / T, desc="Denoising")
        x = ((x.clamp(-1, 1) + 1) / 2).cpu()
        return [to_pil(im[0].numpy()) for im in x]
    except Exception as e:
        raise gr.Error(f"Diffusion failed: {e}")


# ------------------------------------------------ RAG (Part D)
_rag = {}


def load_chunks():
    try:
        import json
        texts = json.load(open(hf_hub_download(HF_REPO, "rag/chunks.json")))
        doc_ids = np.load(hf_hub_download(HF_REPO, "rag/chunk_doc_ids.npy"))
        return texts, doc_ids
    except Exception:
        from bioasq import load_corpus
        from chunking import build_chunks
        return build_chunks(load_corpus())


def rag_resources():
    if "index" not in _rag:
        from embedding import load_encoder
        from search import Index
        from generation import load_generator
        emb = np.load(get_file("results/index/chunk_embeddings.npy", "rag/chunk_embeddings.npy"))
        texts, doc_ids = load_chunks()
        assert emb.shape[0] == len(texts), "embeddings and chunks do not match"
        _rag.update(index=Index(emb, doc_ids), texts=texts, doc_ids=doc_ids,
                    enc=load_encoder(DEVICE), gen=load_generator(DEVICE))
    return _rag


def rag_answer(question):
    if not question or not question.strip():
        return "Please type a question.", ""
    try:
        from embedding import embed_texts
        from generation import answer_question, cited_numbers
        r = rag_resources()
        etok, enc = r["enc"]
        gtok, gen = r["gen"]
        qv = embed_texts([question], etok, enc, DEVICE)[0]
        idx, scores = r["index"].search_chunks(qv, k=5)
        answer = answer_question(question, [r["texts"][i] for i in idx], gtok, gen, DEVICE)
        cited = set(cited_numbers(answer))
        head = f"### Answer\n\n{answer}\n\n> **{NOTICE}**"
        parts = ["### Retrieved passages\n"]
        for n, (i, s) in enumerate(zip(idx, scores), start=1):
            tag = "  (cited)" if n in cited else ""
            parts.append(f"**[{n}] abstract id {int(r['doc_ids'][i])}** (score {s:.3f}){tag}\n\n{r['texts'][i]}\n")
        return head, "\n".join(parts)
    except Exception as e:
        raise gr.Error(f"RAG failed: {e}")
# ------------------------------------------------ MAE (Part A)
class MAEEncoder(nn.Module):
    def __init__(self, dim=192, depth=6, heads=3, ff=768, n=64, patch_dim=192):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, n, dim))
        self.patch_embed = nn.Linear(patch_dim, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, ff, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, patches, keep=None):
        x = self.patch_embed(patches) + self.pos_embed
        if keep is not None:                                   # keep only the visible patches
            x = torch.gather(x, 1, keep.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        return self.norm(self.transformer(x))


class MAEDecoder(nn.Module):
    def __init__(self, enc_dim=192, dim=128, depth=2, heads=4, ff=512, n=64, patch_dim=192):
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n, dim))
        self.projection = nn.Linear(enc_dim, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, ff, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.output = nn.Linear(dim, patch_dim)

    def forward(self, enc_out, keep):
        x = self.projection(enc_out)
        B, n, d = x.size(0), self.pos_embed.size(1), x.size(-1)
        full = self.mask_token.expand(B, n, d)                 # mask token at every position...
        full = full.scatter(1, keep.unsqueeze(-1).expand(-1, -1, d), x)   # ...except the visible ones
        return self.output(self.transformer(full + self.pos_embed))


class MAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = MAEEncoder()
        self.decoder = MAEDecoder()


_mae = {}


def mae_models():
    if "m" not in _mae:
        m = MAE()
        sd = load_ckpt(get_file("results/mae_weights.pth", "mae/mae_weights.pth"))
        print("MAE load:", m.load_state_dict(sd, strict=True))   # fails loudly if names differ
        clf = nn.Linear(192, 10)
        clf.load_state_dict(load_ckpt(get_file("results/mae_classifier.pth", "mae/mae_classifier.pth")))
        _mae["m"] = m.cpu().eval()
        _mae["clf"] = clf.cpu().eval()
    return _mae["m"], _mae["clf"]


def eurosat_test():
    if "x" not in _mae:
        from eurosat import load_eurosat_split, CLASS_NAMES
        x, y = load_eurosat_split("test")
        _mae.update(x=x, y=y, names=CLASS_NAMES)
    return _mae["x"], _mae["y"], _mae["names"]


def mae_predict(tile_index):
    try:
        from eurosat import patchify, unpatchify
        m, clf = mae_models()
        x, y, names = eurosat_test()
        i = int(tile_index)
        patches = patchify(x[i:i + 1])                          # (1, 64, 192)
        g = torch.Generator().manual_seed(i)                    # same tile -> same mask
        ids = torch.rand(1, 64, generator=g).argsort(dim=1)
        keep, hide = ids[:, :16], ids[0, 16:]                   # keep 16, mask 48 (75%)
        with torch.no_grad():
            pred = m.decoder(m.encoder(patches, keep), keep)    # (1, 64, 192)
            feat = m.encoder(patches).mean(dim=1)               # all 64 patches, no masking
            probs = torch.softmax(clf(feat), dim=1)[0]
        masked_in = patches.clone(); masked_in[0, hide] = 0.5   # masked patches grey
        recon = patches.clone();     recon[0, hide] = pred[0, hide]   # paste predictions into masked spots
        def show(p):
            return to_pil(unpatchify(p)[0].permute(1, 2, 0).numpy(), scale=4)
        top = int(probs.argmax())
        label = f"{names[top]} ({probs[top]:.0%} confidence)   |   true class: {names[int(y[i])]}"
        return show(masked_in), show(recon), show(patches), label
    except Exception as e:
        raise gr.Error(f"MAE failed: {e}")
# ------------------------------------------------ UI
theme = gr.themes.Soft(
    primary_hue="teal",       # buttons, sliders, active tab
    secondary_hue="amber",    # small accents
    neutral_hue="slate",      # text and borders
).set(
    body_background_fill="#F7FAFC",
    block_background_fill="#FFFFFF",
    block_border_color="#E2E8F0",
    button_primary_background_fill="#0D9488",
    button_primary_background_fill_hover="#0F766E",
    button_primary_text_color="#FFFFFF",
)

FORCE_LIGHT = "() => { document.body.classList.remove('dark'); }"

with gr.Blocks(title="MAE, VAE, Diffusion and RAG", theme=theme, js=FORCE_LIGHT) as demo:
    gr.Markdown("# Four ways to generate: MAE, VAE, Diffusion and RAG")

    with gr.Tab("MAE"):
        tile = gr.Slider(0, 5399, value=0, step=1, label="EuroSAT test tile index")
        btn_mae = gr.Button("Run MAE")
        with gr.Row():
            i1 = gr.Image(label="Masked input (75%)")
            i2 = gr.Image(label="Reconstruction")
            i3 = gr.Image(label="Original")
        txt = gr.Textbox(label="Predicted land-cover class")
        btn_mae.click(mae_predict, tile, [i1, i2, i3, txt])

    with gr.Tab("VAE"):
        btn_vae = gr.Button("Generate 16 new characters")
        gal_vae = gr.Gallery(label="Samples (z ~ N(0, I))", columns=8, rows=2, height=300)
        btn_vae.click(vae_random, None, gal_vae)
        gr.Markdown("### Morph between two characters")
        with gr.Row():
            dd_a = gr.Dropdown(label="First character", choices=[])
            dd_b = gr.Dropdown(label="Second character", choices=[])
        alpha = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Morph amount")
        with gr.Row():
            m_a = gr.Image(label="Character A")
            m_mid = gr.Image(label="Morph")
            m_b = gr.Image(label="Character B")
        for c in (dd_a, dd_b, alpha):
            c.change(vae_morph, [dd_a, dd_b, alpha], [m_a, m_mid, m_b])

        def init_dd():
            try:
                names = uhat_test()[2]
                return gr.update(choices=names, value=names[0]), gr.update(choices=names, value=names[1])
            except Exception as e:
                raise gr.Error(f"Could not load UHaT test images (is starter/data/uhat unzipped?): {e}")
        demo.load(init_dd, None, [dd_a, dd_b])

    with gr.Tab("Diffusion"):
        gr.Markdown("Character ids 0 to 39. 1000 denoising steps per click.")
        dd_char = gr.Dropdown(label="Character id", choices=[str(i) for i in range(40)], value="0")
        btn_d = gr.Button("Generate 8 samples")
        gal_d = gr.Gallery(label="Samples", columns=8, rows=1, height=200)
        btn_d.click(ddpm_generate, dd_char, gal_d)

    with gr.Tab("RAG"):
        q = gr.Textbox(label="Ask a biomedical research question",
                       placeholder="e.g. What is the mechanism of action of durvalumab?")
        btn_r = gr.Button("Answer")
        out_a = gr.Markdown()
        out_p = gr.Markdown()
        btn_r.click(rag_answer, q, [out_a, out_p])

if __name__ == "__main__":
    demo.launch()