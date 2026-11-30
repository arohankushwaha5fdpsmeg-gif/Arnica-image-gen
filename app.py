import torch
import torch.nn as nn
import mathimport torch.nn.functional as Ffrom torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
import randomimport matplotlib.pyplot as plt
from torchvision.utils import make_grid
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch
import torch.nn.functional as Fimport re
from collections import Counter
import copyfrom transformers import CLIPProcessor, CLIPModelimport os
from google.colab import drive
import os
from google.colab import driveimport io
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
from datasets import load_dataset
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
from torchvision import transformsimport timeimport os
import random
from transformers import Swin2SRForImageSuperResolution, Swin2SRImageProcessor
import numpy as np
import torch.nn.functional as F
from torchvision import transforms
import gradio as gr
from torchvision.utils import make_grid
from transformers import CLIPProcessor, CLIPModel
from torch.utils.data import DataLoader


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
class SimpleTokenizer:
      def __init__(self, vocab_words, max_len=16):
          self.word2idx = {"<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3}
          for idx, word in enumerate(vocab_words, start=4):
            self.word2idx[word.lower()] = idx
          self.max_len = max_len
          self.vocab_size = len(self.word2idx)
      def encode(self, text):
        tokens = [self.word2idx["<BOS>"]]
        for word in text.lower().split():
          tokens.append(self.word2idx.get(word, self.word2idx["<UNK>"]))
        tokens.append(self.word2idx["<EOS>"])

        tokens = tokens[:self.max_len]
        tokens += [self.word2idx["<PAD>"]] * (self.max_len - len(tokens))
        return torch.tensor(tokens, dtype=torch.long)
sample_vocab = [
      "a", "realistic", "photo", "of", "red", "blue", "yellow", "flower",
          "rose", "sunflower", "water", "droplets", "sunlight", "macro", "sharp", "with"
]
tokenizer = SimpleTokenizer(sample_vocab, max_len=16)
prompt = "a realistic macro photo of a red rose with water droplets"
tokens = tokenizer.encode(prompt).unsqueeze(0).to(device)

print("Token IDs:", tokens)
print("Token Shape:", tokens.shape)
class TextBrainEncoder(nn.Module):
      def __init__(self, vocab_size, embed_dim=256, num_heads=8, num_layers=4, max_len=16):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, embed_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(embed_dim)

      def forward(self, token_ids):
        pad_mask = (token_ids == 0)
        x = self.token_embedding(token_ids) + self.pos_embedding[:, :token_ids.size(1), :]
        x = self.transformer(x, src_key_padding_mask=pad_mask)
        return self.final_norm(x)
brain = TextBrainEncoder(vocab_size=tokenizer.vocab_size, embed_dim=256).to(device)

text_embeddings = brain(tokens)
print("Brain Output Shape:", text_embeddings.shape)  # Expected: (1, 16, 256)


class PatchEmbed(nn.Module):
    def __init__(self, img_size=64, patch_size=4, in_channels=3, embed_dim=256):
      super().__init__()
      self.img_size = img_size
      self.patch_size = patch_size
      self.num_patches = (img_size // patch_size) ** 2

      # A Conv2d with stride=patch_size cleanly chops the image into patches
      self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
      # x: (B, 3, 64, 64) -> (B, embed_dim, 16, 16) -> (B, 256 patches, embed_dim)
      x = self.proj(x).flatten(2).transpose(1, 2)
      return x

def unpatchify(x, patch_size=4, img_size=64, channels=3):
  # Converts sequence (B, 256, patch_size*patch_size*3) back to (B, 3, 64, 64)
  h = w = img_size // patch_size
  x = x.reshape(x.shape[0], h, w, patch_size, patch_size, channels)
  x = torch.einsum("nhwpqc->nchpwq", x)
  return x.reshape(x.shape[0], channels, img_size, img_size)
class TimestepEmbedder(nn.Module):
      def __init__(self, embed_dim=256, freq_dim=128):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim)
        )
      def forward(self, t):
        # t is a 1D tensor of floats between 0 and 1, shape (B,)
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None] * freqs[None, :] * 1000.0
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(embedding)
class DiTBlock(nn.Module):
      def __init__(self, embed_dim=256, num_heads=8):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

        self.norm2 = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

        self.norm3 = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )

        # Projects timestep t into 6 modulation parameters (shift & scale for 3 layers)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embed_dim, 6 * embed_dim)
        )

      def forward(self, x, t_emb, text_emb):
        shift_msa, scale_msa, shift_ca, scale_ca, shift_mlp, scale_mlp = (
            self.adaLN_modulation(t_emb).chunk(6, dim=1)
      )
      # 1. Self-Attention (Image patches talk to each other)
      h = self.norm1(x) * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
      x = x + self.self_attn(h, h, h)[0]
      # 2. Cross-Attention (Image patches read the Brain's text embeddings)
      h = self.norm2(x) * (1 + scale_ca.unsqueeze(1)) + shift_ca.unsqueeze(1)
      x = x + self.cross_attn(query=h, key=text_emb, value=text_emb)[0]
      # 3. Feed-Forward Network (Refines textures & colors)
      h = self.norm3(x) * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
      x = x + self.mlp(h)
      return x
class ArtistDiT(nn.Module):
      def __init__(self, img_size=64, patch_size=4, in_channels=3, embed_dim=256, depth=6, num_heads=8):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels

        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, self.patch_embed.num_patches, embed_dim) * 0.02)
        self.t_embedder = TimestepEmbedder(embed_dim)

        self.blocks = nn.ModuleList([
            DiTBlock(embed_dim, num_heads) for _ in range(depth)

        ])
        self.final_norm = nn.LayerNorm(embed_dim)
        self.final_linear = nn.Linear(embed_dim, patch_size * patch_size * in_channels)

      def forward(self, noisy_img, t, text_emb):
        # 1. Convert image into patch tokens + 2D positional embedding
        x = self.patch_embed(noisy_img) + self.pos_embed
        t_emb = self.t_embedder(t)

        # 2. Pass through Transformer blocks guided by time & text
        for block in self.blocks:
          x = block(x, t_emb, text_emb)

        # 3. Project back to pixel space
        x = self.final_linear(self.final_norm(x))
        return unpatchify(x, self.patch_size, self.img_size, self.in_channels)
artist = ArtistDiT(img_size=64, patch_size=4, embed_dim=256, depth=6, num_heads=8).to(device)

# Create dummy noisy image (Batch=1, Channels=3, 64x64) and timestep t=0.5
dummy_noisy_img = torch.randn(1, 3, 64, 64, device=device)
dummy_t = torch.tensor([0.5], device=device)

# Forward pass using text_embeddings created in Cell 5!
predicted_velocity = artist(dummy_noisy_img, dummy_t, text_embeddings)

print("Artist Input Image Shape:", dummy_noisy_img.shape)
print("Artist Output Velocity Shape:", predicted_velocity.shape)  # Expected: (1, 3, 64, 64)
print(f"Total Artist Parameters: {sum(p.numel() for p in artist.parameters()):,}")


class RectifiedFlowPathfinder:
    def __init__(self, steps=25, cfg_scale=4.0):
      self.steps = steps
      self.cfg_scale = cfg_scale

    def get_train_sample(self, real_images):
      """Creates a straight-line noisy image x_t and target velocity v."""
      B = real_images.shape
      t = torch.rand(B, device=real_images.device)  # Random time between 0 and 1
      noise = torch.randn_like(real_images)          # Pure random noise (x_0)

      t_view = t.view(B, 1, 1, 1)
      x_t = (1.0 - t_view) * noise + t_view * real_images
      target_velocity = real_images - noise          # Straight line toward real ima
      return x_t, t, target_velocity

    @torch.no_grad()
    def generate(self, artist, brain, tokenizer, prompt, img_size=64, num_images=4):
      """Walks along the predicted straight line from noise (t=0) to image (t=1)."""
      artist.eval()
      brain.eval()
      # Encode both the user prompt and an empty prompt for Classifier-Free Guidance
      cond_tokens = tokenizer.encode(prompt).unsqueeze(0).repeat(num_images, 1).to(device)
      uncond_tokens = tokenizer.encode("").unsqueeze(0).repeat(num_images, 1).to(device)

      cond_emb = brain(cond_tokens)
      uncond_emb = brain(uncond_tokens)

      # Start from pure random noise
      img = torch.randn(num_images, 3, img_size, img_size, device=device)
      dt = 1.0 / self.steps

      for i in range(self.steps):
        t = torch.full((num_images,), i / self.steps, device=device)

        # Predict velocity with and without text prompt
        v_cond = artist(img, t, cond_emb)
        v_uncond = artist(img, t, uncond_emb)

        # Push the image strongly toward the text prompt
        velocity = v_uncond + self.cfg_scale * (v_cond - v_uncond)
        img = img + velocity * dt  # Take one step along the straight line

      return (img.clamp(-1, 1) + 1) / 2  # Scale back to [0, 1] for viewing

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Lambda(lambda t: (t * 2) - 1)
])

dataset = datasets.Flowers102(root="./data", split="train", download=True, transform=transform)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True, drop_last=True)

# Map class IDs to descriptive prompts (we will upgrade this with an AI captioner next!)
flower_prompts = [
    "a realistic macro photo of a colorful flower",
    "a sharp close up photo of blooming flower petals in sunlight",
    "a realistic garden flower with natural lighting
]
print(f"Loaded {len(dataset)} training images.")



pathfinder = RectifiedFlowPathfinder(steps=25, cfg_scale=4.0)
optimizer = torch.optim.AdamW(
    list(brain.parameters()) + list(artist.parameters()),
    lr=3e-4,
    weight_decay=1e-4
)

EPOCHS = 40  # Increase to 150+ for crisp petals

for epoch in range(EPOCHS):
  brain.train()
  artist.train()
  total_loss = 0

  for images, _ in dataloader:
    images = images.to(device)
    B = images.shape

    # Pick random descriptive prompts (drop text 10% of the time for CFG)
    batch_tokens = []
    for _ in range(B):
      text = "" if random.random() < 0.1 else random.choice(flower_prompts)
      batch_tokens.append(tokenizer.encode(text))
      batch_tokens = torch.stack(batch_tokens).to(device)

      # 1. Brain encodes text
      text_emb = brain(batch_tokens)

      # 2. Pathfinder creates straight-line noisy images
      x_t, t, target_v = pathfinder.get_train_sample(images)

      # 3. Artist predicts velocity
      pred_v = artist(x_t, t, text_emb)

      loss = F.mse_loss(pred_v, target_v)
      optimizer.zero_grad()
      loss.backward()
      optimizer.step()
      total_loss += loss.item()

    if (epoch + 1) % 10 == 0:
      print(f"Epoch {epoch+1}/{EPOCHS} | Flow Loss: {total_loss/len(dataloader):.4f}")

generated = pathfinder.generate(
    artist=artist,
    brain=brain,
    tokenizer=tokenizer,
    prompt="a realistic macro photo of a red rose in sunlight",
    img_size=64,
    num_images=4
)

grid = make_grid(generated.cpu(), nrow=2)
plt.figure(figsize=(6, 6))
plt.imshow(grid.permute(1, 2, 0))
plt.axis("off")
plt.show()


# Load a lightweight Vision-Language AI to write dense captions for your dataset
caption_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)

def auto_caption_image(pil_image):
    inputs = caption_processor(pil_image, text="a detailed photograph of", return_tensors="pt").to(device)
    out = caption_model.generate(**inputs, max_new_tokens=30)
    return caption_processor.decode(out, skip_special_tokens=True)

#Test on the first image of your dataset!
raw_dataset = datasets.Flowers102(root="./data", split="train", download=True)
sample_img, _ = raw_dataset
print("AI-Generated Synthetic Caption:", auto_caption_image(sample_img))


class LatentVAE(nn.Module):
    def __init__(self, in_channels=3, latent_channels=8):
      super().__init__()
      # Encoder: 256x256 -> 128 -> 64 -> 32
      self.encoder = nn.Sequential(
           nn.Conv2d(in_channels, 64, 4, 2, 1), nn.SiLU(),
           nn.Conv2d(64, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.SiLU(),
           nn.Conv2d(128, 256, 4, 2, 1), nn.GroupNorm(16, 256), nn.SiLU(),
           nn.Conv2d(256, latent_channels * 2, 3, 1, 1)  # Outputs mean & logvar
      )
      # Decoder: 32x32 -> 64 -> 128 -> 256
      self.decoder = nn.Sequential(
          nn.Conv2d(latent_channels, 256, 3, 1, 1), nn.SiLU(),
          nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.GroupNorm(16, 128), nn.SiLU(),
          nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.GroupNorm(8, 64), nn.SiLU(),
          nn.ConvTranspose2d(64, in_channels, 4, 2, 1), nn.Tanh()
      )

    def encode(self, x):
      h = self.encoder(x)
      mean, logvar = torch.chunk(h, 2, dim=1)
      std = torch.exp(0.5 * torch.clamp(logvar, -10, 2))
      z = mean + std * torch.randn_like(std)
      return z, mean, logvar

    def decode(self, z):
      return self.decoder(z)

    def forward(self, x):
      z, mean, logvar = self.encode(x)
      return self.decode(z), mean, logvar

vae = LatentVAE(latent_channels=8).to(device)
print("VAE Compressor Ready. Compresses 256x256 -> 32x32x8 latents.")
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform_256 = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Lambda(lambda t: (t * 2) - 1)
])

dataset_256 = datasets.Flowers102(root="./data", split="train", download=True, transform=transform_256)
loader_256 = DataLoader(dataset_256, batch_size=16, shuffle=True, drop_last=True)
vae_opt = torch.optim.AdamW(vae.parameters(), lr=2e-4)

for epoch in range(15):  # Increase to 40+ for razor-sharp reconstruction
  vae.train()
  for imgs, _ in loader_256:
    imgs = imgs.to(device)
    recon, mean, logvar = vae(imgs)

    # Strict reconstruction loss (L1 + MSE) + tiny KL regularization
    recon_loss = F.l1_loss(recon, imgs) + F.mse_loss(recon, imgs)
    kl_loss = -0.5 * torch.mean(1 + logvar - mean.pow(2) - logvar.exp())
    loss = recon_loss + 1e-5 * kl_loss

    vae_opt.zero_grad()
    loss.backward()
    vae_opt.step()
  if (epoch + 1) % 5 == 0:
    print(f"VAE Epoch {epoch+1}/15 | Reconstruction Loss: {recon_loss.item():.4f}")

vae.eval()

caption_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)

raw_ds = datasets.Flowers102(root="./data", split="train", download=True)
synthetic_captions = []

print("Generating synthetic AI captions for dataset...")
for i in range(len(raw_ds)):
  pil_img, _ = raw_ds[i]
  inputs = caption_processor(pil_img, text="a detailed realistic close up photo of", return_tensors="pt").to(device)
  with torch.no_grad():
    out = caption_model.generate(**inputs, max_new_tokens=25)
    cap = caption_processor.decode(out, skip_special_tokens=True)
    synthetic_captions.append(cap)

# Extract all unique words automatically to build the Brain's vocabulary
word_counts = Counter()
for cap in synthetic_captions:
  words = re.findall(r"[a-z]+", cap.lower())
  word_counts.update(words)

  auto_vocab = [w for w, count in word_counts.items() if count >= 1]
  tokenizer = SimpleTokenizer(auto_vocab, max_len=24)

print(f"Built Dynamic Vocabulary with {tokenizer.vocab_size} words!")
print("Sample AI Caption:", synthetic_captions)


# Re-initialize Brain with the new expanded vocabulary
brain = TextBrainEncoder(vocab_size=tokenizer.vocab_size, embed_dim=256, num_layers=4, max_len=24).to(device)

# Initialize Artist for 32x32 latent space with 8 channels (decodes to 256x256!)
artist = ArtistDiT(img_size=32, patch_size=2, in_channels=8, embed_dim=384, depth=8, num_heads=8).to(device)

# Create EMA (Exponential Moving Average) shadow copy of the Artist
ema_artist = copy.deepcopy(artist).eval()
for p in ema_artist.parameters():
    p.requires_grad_(False)

@torch.no_grad()
def update_ema(ema_model, model, decay=0.995):
  for ema_p, p in zip(ema_model.parameters(), model.parameters()):
      ema_p.data.mul_(decay).add_(p.data, alpha=1 - decay)


# Custom dataset pairing 256x256 images with their exact synthetic AI captions
class CaptionedDataset(torch.utils.data.Dataset):
    def __init__(self, img_ds, captions):
        self.img_ds = img_ds
        self.captions = captions
    def __len__(self):
        return len(self.img_ds)
    def __getitem__(self, idx):
        img, _ = self.img_ds[idx]
        return img, self.captions[idx]

train_ds = CaptionedDataset(dataset_256, synthetic_captions)
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=True)

pathfinder = RectifiedFlowPathfinder(steps=30, cfg_scale=5.0)
optimizer = torch.optim.AdamW(
    list(brain.parameters()) + list(artist.parameters()),
    lr=3e-4, betas=(0.9, 0.95), weight_decay=0.03
)
EPOCHS = 50
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

for epoch in range(EPOCHS):
  brain.train()
  artist.train()
  total_loss = 0.0

  for imgs, caps in train_loader:
      imgs = imgs.to(device)

      # Compress 256x256 images to 32x32x8 latents using frozen VAE
      with torch.no_grad():
        latents, _, _ = vae.encode(imgs)
        latents = latents * 0.5  # Normalize latent variance

      # Encode synthetic captions (10% dropout for strict Classifier-Free Guidance)
      tokens = torch.stack([
          tokenizer.encode("" if random.random() < 0.1 else c) for c in caps
      ]).to(device)
      text_emb = brain(tokens)

      # Straight-line Rectified Flow step
      x_t, t, target_v = pathfinder.get_train_sample(latents)
      pred_v = artist(x_t, t, text_emb)

      # Strict Huber + MSE hybrid loss (resists outlier noise spikes)
      loss = F.mse_loss(pred_v, target_v) + 0.5 * F.smooth_l1_loss(pred_v, target_v)

      optimizer.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(list(brain.parameters()) + list(artist.parameters()), max_norm=1.0)
      optimizer.step()
      update_ema(ema_artist, artist)
      total_loss += loss.item()

   scheduler.step()
   if (epoch + 1) % 10 == 0:
      print(f"Strict Pre-Train Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f}")


clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

@torch.no_grad()
def score_realism_and_prompt(images_0_to_1, prompt_text):
    """Uses CLIP to score how well generated images match the prompt + realism keywords."""
    pil_list = [transforms.ToPILImage()(img.cpu()) for img in images_0_to_1]
    strict_prompt = f"{prompt_text}, sharp focus, realistic lighting, high detail photography"
    inputs = clip_processor(text=[strict_prompt], images=pil_list, return_tensors="pt", padding=True).to(device)
    outputs = clip_model(**inputs)
    # Returns a realism + alignment score per image
    return outputs.logits_per_image.squeeze(-1)


# Freeze a reference copy of the pre-trained Artist so fine-tuning doesn't break image structure
ref_artist = copy.deepcopy(ema_artist).eval()
for p in ref_artist.parameters():
    p.requires_grad_(False)

    dpo_optimizer = torch.optim.AdamW(artist.parameters(), lr=3e-5, weight_decay=0.05)
    beta_dpo = 50.0  # Strictness penalty against deviating too far from reference

    fine_tune_prompts = random.sample(synthetic_captions, k=min(32, len(synthetic_captions)))

    print("Starting Strict Aesthetic & Alignment DPO Fine-Tuning...")
    for step, prompt in enumerate(fine_tune_prompts):
        artist.eval()
        # 1. Generate 2 candidate latents from the same prompt
        cond_tokens = tokenizer.encode(prompt).unsqueeze(0).repeat(2, 1).to(device)
        text_emb = brain(cond_tokens)

        z = torch.randn(2, 8, 32, 32, device=device)
        dt = 1.0 / 20
        with torch.no_grad():
          for i in range(20):
            t = torch.full((2,), i / 20, device=device)
            z = z + artist(z, t, text_emb) * dt
          decoded_imgs = (vae.decode(z / 0.5).clamp(-1, 1) + 1) / 2

        # 2. CLIP Critic picks the Winner (sharp/accurate) and Loser (blurry/off-prompt)
        scores = score_realism_and_prompt(decoded_imgs, prompt)
        win_idx = torch.argmax(scores).item()
        lose_idx = 1 - win_idx

        z_win = z[win_idx:win_idx+1]
        z_lose = z[lose_idx:lose_idx+1]

        # 3. Strict DPO Flow Loss: reward velocity toward z_win, penalize velocity toward z_lose
        artist.train()
        t_rand = torch.rand(1, device=device)
        noise = torch.randn_like(z_win)

        x_t_win = (1 - t_rand) * noise + t_rand * z_win
        x_t_lose = (1 - t_rand) * noise + t_rand * z_lose

        v_win_target = z_win - noise
        v_lose_target = z_lose - noise

        # Compare active model vs frozen reference model
        loss_model_win = F.mse_loss(artist(x_t_win, t_rand, text_emb[:1]), v_win_target)
        loss_model_lose = F.mse_loss(artist(x_t_lose, t_rand, text_emb[:1]), v_lose_target)

        with torch.no_grad():
           loss_ref_win = F.mse_loss(ref_artist(x_t_win, t_rand, text_emb[:1]), v_win_target)
           loss_ref_lose = F.mse_loss(ref_artist(x_t_lose, t_rand, text_emb[:1]), v_lose_target)

        diff = (loss_model_win - loss_ref_win) - (loss_model_lose - loss_ref_lose)
        dpo_loss= -F.logsigmoid(-beta_dpo * diff)

        dpo_optimizer.zero_grad()
        dpo_loss.backward()
        torch.nn.utils.clip_grad_norm_(artist.parameters(), max_norm=0.5)
        dpo_optimizer.step()

        if (step + 1) % 8 == 0:
           print(f"Fine-Tune Step {step+1}/{len(fine_tune_prompts)} | DPO Loss: {dpo_loss.item():.4f} | Top CLIP Score: {scores[win_idx].item():.2f}")

@torch.no_grad()
def generate_hd_images(prompt, num_images=4, steps=35, cfg_scale=5.5):
    artist.eval()
    brain.eval()
    vae.eval()

    cond_tokens = tokenizer.encode(prompt).unsqueeze(0).repeat(num_images, 1).to(device)
    uncond_tokens = tokenizer.encode("").unsqueeze(0).repeat(num_images, 1).to(device)

    cond_emb = brain(cond_tokens)
    uncond_emb = brain(uncond_tokens)

    # Generate in 32x32x8 latent space
    latents = torch.randn(num_images, 8, 32, 32, device=device)
    dt = 1.0 / steps

    for i in range(steps):
      t = torch.full((num_images,), i / steps, device=device)
      v_cond = artist(latents, t, cond_emb)
      v_uncond = artist(latents, t, uncond_emb)
      latents = latents + (v_uncond + cfg_scale * (v_cond - v_uncond)) * dt

    # Decode latents back to 256x256 RGB pixels!
    hd_images = vae.decode(latents / 0.5)
    return (hd_images.clamp(-1, 1) + 1) / 2

hd_results = generate_hd_images("a detailed realistic close up photo of a red flower", num_images=4)
grid = make_grid(hd_results.cpu(), nrow=2)
plt.figure(figsize=(8, 8))
plt.imshow(grid.permute(1, 2, 0))
plt.axis("off")
plt.show()


# 1. Mount Google Drive
drive.mount('/content/drive')

save_dir = "/content/drive/MyDrive/Custom_DiT_Generator"
os.makedirs(save_dir, exist_ok=True)
ckpt_path = os.path.join(save_dir, "full_pipeline_checkpoint.pt")

# 2. Bundle all weights, EMA weights, and dynamic tokenizer vocabulary
checkpoint = {
    "vae_state": vae.state_dict(),
    "brain_state": brain.state_dict(),
    "artist_state": artist.state_dict(),
    "ema_artist_state": ema_artist.state_dict(),
    "word2idx": tokenizer.word2idx,
    "max_len": tokenizer.max_len
}
torch.save(checkpoint, ckpt_path)
print(f"Checkpoint successfully saved to: {ckpt_path}")


drive.mount('/content/drive')
ckpt_path = "/content/drive/MyDrive/Custom_DiT_Generator/full_pipeline_checkpoint.pt"

if os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=device)

    # 1. Restore the exact dynamic vocabulary
    tokenizer = SimpleTokenizer([], max_len=ckpt["max_len"])
    tokenizer.word2idx = ckpt["word2idx"]
    tokenizer.vocab_size = len(tokenizer.word2idx)

    # 2. Rebuild models with matching vocabulary size & load weights
    vae = LatentVAE(latent_channels=8).to(device)
    vae.load_state_dict(ckpt["vae_state"])
    vae.eval()

    brain = TextBrainEncoder(vocab_size=tokenizer.vocab_size, embed_dim=256, num_layers=4, max_len=ckpt["max_len"]).to(device)
    brain.load_state_dict(ckpt["brain_state"])
    brain.eval()

    artist = ArtistDiT(img_size=32, patch_size=2, in_channels=8, embed_dim=384, depth=8, num_heads=8).to(device)
    artist.load_state_dict(ckpt["artist_state"])
    artist.eval()

    ema_artist = ArtistDiT(img_size=32, patch_size=2, in_channels=8, embed_dim=384, depth=8, num_heads=8).to(device)
    ema_artist.load_state_dict(ckpt["ema_artist_state"])
    ema_artist.eval()

    print(f"Loaded full checkpoint! Vocabulary size: {tokenizer.vocab_size}")
else:
    print("No checkpoint found at:", ckpt_path)


class FastMultiThreadStreamDataset(IterableDataset):
    def __init__(self, dataset_name="mlfoundations/datacomp_1b", img_size=256, threads_per_worker=16):
        self.dataset_name = dataset_name
        self.threads_per_worker = threads_per_worker
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Lambda(lambda t: (t * 2) - 1)
        ])

    def _fetch_single(self, session, item):
      url, caption = item
      try:
        resp = session.get(url, timeout=1.5)
        if resp.status_code == 200:
          img = Image.open(io.BytesIO(resp.content)).convert("RGB")
          return self.transform(img), caption
      except Exception:
         return None
      return None

    def __iter__(self):
      stream = load_dataset(self.dataset_name, split="train", streaming=True)

    # Split stream cleanly across PyTorch DataLoader workers so no two workers download the same URL
    worker_info = get_worker_info()
    if worker_info is not None:
      stream = stream.shard(num_shards=worker_info.num_workers, index=worker_info.id)


    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})

    buffer = []
    with ThreadPoolExecutor(max_workers=self.threads_per_worker) as executor:
      for sample in stream:
        url = sample.get("url")
        caption = sample.get("text", "")
        if not url or not caption:
          continue
        buffer.append((url, caption))

        # Once we collect 32 candidate URLs, download all 32 in parallel!
        if len(buffer) >= 32:
          futures = [executor.submit(self._fetch_single, session, item) for item in buffer]
          for future in as_completed(futures):
            result = future.result()
            if result is not None:
              yield result
          buffer.clear()


fast_stream_ds = FastMultiThreadStreamDataset(
    dataset_name="mlfoundations/datacomp_1b",
    img_size=256,
    threads_per_worker=16
)
# 4 CPU workers * 16 threads = up to 64 concurrent downloads feeding your GPU
live_loader = DataLoader(
    fast_stream_ds,
    batch_size=16,
    num_workers=4,
    pin_memory=True,
    prefetch_factor=2
)

# Quick speed test: fetch 1 batch (16 live web images)
start = time.time()
sample_imgs, sample_caps = next(iter(live_loader))
print(f"Fetched batch of {sample_imgs.shape} in {time.time() - start:.2f} seconds!")
print("Sample live caption:", sample_caps)
from transformers import BlipProcessor, BlipForConditionalGeneration

# Load BLIP in half-precision (float16) on GPU so batch re-captioning is ultra-fast
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base",
    torch_dtype=torch.float16
).to(device).eval()

@torch.no_grad()
def recaption_batch_on_gpu(imgs_tensor_neg1_to_1):
  """Converts a batch of [-1, 1] tensors into clean, detailed synthetic captions."""
  #Convert [-1, 1] tensor batch back to [0, 1] for BLIP processor
  imgs_0_to_1 = ((imgs_tensor_neg1_to_1.clamp(-1, 1) + 1) / 2).cpu()
  pil_batch = [transforms.ToPILImage()(img) for img in imgs_0_to_1]

  # Prompt BLIP to describe visual realism, lighting, and subjects
  prompts = ["a detailed realistic photograph of"] * len(pil_batch)
  inputs = blip_processor(images=pil_batch, text=prompts, return_tensors="pt", padding=True).to(device, torch.float16)

  out_ids = blip_model.generate(**inputs, max_new_tokens=24)
  return blip_processor.batch_decode(out_ids, skip_special_tokens=True)

print("GPU Batched BLIP Re-Captioner Ready!")

# 1. Mount Google Drive & setup checkpoint path
drive.mount('/content/drive')
save_dir = "/content/drive/MyDrive/Custom_DiT_Generator"
os.makedirs(save_dir, exist_ok=True)
ckpt_path = os.path.join(save_dir, "live_stream_checkpoint.pt")

# 2. Open-Stream Hash Tokenizer (handles any synthetic word on the fly)
class OpenStreamTokenizer:
    def __init__(self, vocab_size=8192, max_len=24):
        self.vocab_size = vocab_size
        self.max_len = max_len

    def encode(self, text):
        tokens = [1]  # <BOS>
        for word in text.lower().split():
          token_id = (abs(hash(word)) % (self.vocab_size - 3)) + 3
          tokens.append(token_id)
        tokens.append(2)  # <EOS>
        tokens = tokens[:self.max_len]
        tokens += [0] * (self.max_len - len(tokens))
        return torch.tensor(tokens, dtype=torch.long)

stream_tokenizer = OpenStreamTokenizer(vocab_size=8192, max_len=24)
brain = TextBrainEncoder(vocab_size=8192, embed_dim=256, num_layers=4, max_len=24).to(device)

optimizer = torch.optim.AdamW(
    list(vae.parameters()) + list(brain.parameters()) + list(artist.parameters()),
    lr=2e-4, weight_decay=0.03
)
# 3. Preview helper using smooth EMA Artist + Stream Tokenizer
@torch.no_grad()
def preview_ema_generation(prompt, step_num, steps=30, cfg_scale=5.5):
  ema_artist.eval()
  brain.eval()
  vae.eval()

  cond_tokens = stream_tokenizer.encode(prompt).unsqueeze(0).repeat(4, 1).to(device)
  uncond_tokens = stream_tokenizer.encode("").unsqueeze(0).repeat(4, 1).to(device)

  cond_emb = brain(cond_tokens)
  uncond_emb = brain(uncond_tokens)

  latents = torch.randn(4, 8, 32, 32, device=device)
  dt = 1.0 / steps
  for i in range(steps):
      t = torch.full((4,), i / steps, device=device)
      v_cond = ema_artist(latents, t, cond_emb)
      v_uncond = ema_artist(latents, t, uncond_emb)
      latents = latents + (v_uncond + cfg_scale * (v_cond - v_uncond)) * dt

  hd_imgs = (vae.decode(latents / 0.5).clamp(-1, 1) + 1) / 2
  grid = make_grid(hd_imgs.cpu(), nrow=2)
  plt.figure(figsize=(6, 6))
  plt.imshow(grid.permute(1, 2, 0))
  plt.title(f"Step {step_num}: '{prompt}'")
  plt.axis("off")
  plt.show()

# 4. Auto-Resume from Google Drive if checkpoint exists
start_step = 0
if os.path.exists(ckpt_path):
  ckpt = torch.load(ckpt_path, map_location=device)
  vae.load_state_dict(ckpt["vae_state"])
  brain.load_state_dict(ckpt["brain_state"])
  artist.load_state_dict(ckpt["artist_state"])
  ema_artist.load_state_dict(ckpt["ema_artist_state"])
  optimizer.load_state_dict(ckpt["optimizer_state"])
  start_step = ckpt["step"]
  print(f"Resumed automatically from Step {start_step}!")

# 5. Continuous Training Loop with Synthetic BLIP Re-Captioning
MAX_STEPS = 5000
SAVE_EVERY = 500
step = start_step

for imgs, _ in live_loader:
  if step >= MAX_STEPS:
    break

  imgs = imgs.to(device, non_blocking=True)

  # A. Replace noisy web alt-text with clean synthetic BLIP captions!
  clean_captions = recaption_batch_on_gpu(imgs)

  #B. Train VAE Compressor
  vae.train()
  recon, mean, logvar = vae(imgs)
  vae_loss = F.l1_loss(recon, imgs) + F.mse_loss(recon, imgs)

  # C. Encode clean synthetic captions (10% dropout for CFG)
  brain.train()
  artist.train()
  tokens = torch.stack([
      stream_tokenizer.encode("" if random.random() < 0.1 else c) for c in clean_captions
  ]).to(device, non_blocking=True)
  text_emb = brain(tokens)

  # D. Train Artist via Rectified Flow
  latents = mean.detach() * 0.5
  x_t, t, target_v = pathfinder.get_train_sample(latents)
  pred_v = artist(x_t, t, text_emb)
  flow_loss = F.mse_loss(pred_v, target_v) + 0.5 * F.smooth_l1_loss(pred_v, target_v)

  total_loss = vae_loss + flow_loss
  optimizer.zero_grad()
  total_loss.backward()
  torch.nn.utils.clip_grad_norm_(list(brain.parameters()) + list(artist.parameters()), 1.0)
  optimizer.step()
  update_ema(ema_artist, artist)

  step += 1

  if step % 100 == 0:
    print(f"Step {step}/{MAX_STEPS} | VAE: {vae_loss.item():.4f} | Flow: {flow_loss.item():.4f} | Sample Caption: '{clean_captions[0]}'")

  # E. Auto-Checkpoint + Live Visual Preview every 500 steps
  if step % SAVE_EVERY == 0:
    tmp_path = ckpt_path + ".tmp"
    torch.save({
        "step": step,
        "vae_state": vae.state_dict(),
        "brain_state": brain.state_dict(),
        "artist_state": artist.state_dict(),
        "ema_artist_state": ema_artist.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "vocab_size": stream_tokenizer.vocab_size,
        "max_len": stream_tokenizer.max_len
    }, tmp_path)
    os.replace(tmp_path, ckpt_path)
    print(f"--> [Auto-Checkpoint] Saved at Step {step}!")
    preview_ema_generation("a detailed realistic photograph of a red flower in sunlight", step)


device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Mount Google Drive & locate your saved streaming checkpoint
drive.mount('/content/drive')
save_dir = "/content/drive/MyDrive/Custom_DiT_Generator"
ckpt_path = os.path.join(save_dir, "live_stream_checkpoint.pt")
output_dir = os.path.join(save_dir, "generated_images")
os.makedirs(output_dir, exist_ok=True)

# 2. Define the exact OpenStreamTokenizer used during training
class OpenStreamTokenizer:
    def __init__(self, vocab_size=8192, max_len=24):
        self.vocab_size = vocab_size
        self.max_len = max_len

    def encode(self, text):
        tokens = [2]  # <BOS>
        for word in text.lower().split():
            token_id = (abs(hash(word)) % (self.vocab_size - 4)) + 4
            tokens.append(token_id)
            tokens.append(3)  # <EOS>
            tokens = tokens[:self.max_len]
            tokens += [0] * (self.max_len - len(tokens))
            return torch.tensor(tokens, dtype=torch.long)

# 3. Load Checkpoint & Restore Models (Ready for Cell 30 & Cell 31)
if not os.path.exists(ckpt_path):
  raise FileNotFoundError(f"No checkpoint found at {ckpt_path}. Run training first!")

ckpt = torch.load(ckpt_path, map_location=device)
stream_tokenizer = OpenStreamTokenizer(vocab_size=ckpt["vocab_size"], max_len=ckpt["max_len"])

vae = LatentVAE(latent_channels=8).to(device)
vae.load_state_dict(ckpt["vae_state"])
vae.eval()

brain = TextBrainEncoder(vocab_size=ckpt["vocab_size"], embed_dim=256, num_layers=4, max_len=ckpt["max_len"]).to(device)
brain.load_state_dict(ckpt["brain_state"])
brain.eval()

ema_artist = ArtistDiT(img_size=32, patch_size=2, in_channels=8, embed_dim=384, depth=8, num_heads=8).to(device)
ema_artist.load_state_dict(ckpt["ema_artist_state"])
ema_artist.eval()

print(f"Models loaded cleanly from Step {ckpt['step']}! ")




# Load 4x Real-World AI Super-Resolution Upscaler in float16 for fast GPU inference
upscale_processor = Swin2SRImageProcessor.from_pretrained("caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr")
upscale_model = Swin2SRForImageSuperResolution.from_pretrained(
    "caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr",
    torch_dtype=torch.float16
).to(device).eval()

@torch.no_grad()
def upscale_to_1024(pil_img):
  """Upscales a 256x256 PIL image by 4x to 1024x1024 with AI detail restoration."""
  inputs = upscale_processor(pil_img, return_tensors="pt").to(device, torch.float16)
  outputs = upscale_model(**inputs)

  output = outputs.reconstruction.data.squeeze().float().cpu().clamp_(0, 1).numpy()
  output = np.moveaxis(output, 0, -1)
  output = (output * 255.0).round().astype(np.uint8)
  return Image.fromarray(output)

print("4x AI Super-Resolution Upscaler (256x256 -> 1024x1024) Ready!")
def studio_generate(prompt, steps, cfg_scale, seed, enable_4x_upscale):
    if not prompt.strip():
      return None, ":Ready for your command:"

    torch.manual_seed(int(seed))
    ema_artist.eval()
    brain.eval()
    vae.eval()

    # 1. Encode text & empty prompt for Classifier-Free Guidance
    cond_tokens = stream_tokenizer.encode(prompt).unsqueeze(0).to(device)
    uncond_tokens = stream_tokenizer.encode("").unsqueeze(0).to(device)

    with torch.no_grad():
      cond_emb = brain(cond_tokens)
      uncond_emb = brain(uncond_tokens)

      # 2. Rectified Flow straight-line sampling in 32x32x8 latent space
      latents = torch.randn(1, 8, 32, 32, device=device)
      dt = 1.0 / int(steps)

      for i in range(int(steps)):
        t = torch.full((1,), i / int(steps), device=device)
        v_cond = ema_artist(latents, t, cond_emb)
        v_uncond = ema_artist(latents, t, uncond_emb)
        latents = latents + (v_uncond + float(cfg_scale) * (v_cond - v_uncond)) * dt

      # 3. Decode latent into 256x256 image via your custom VAE
      img_tensor = (vae.decode(latents / 0.5).clamp(-1, 1) + 1) / 2
      pil_img = transforms.ToPILImage()(img_tensor.squeeze(0).cpu())

    # 4. Optional 4x AI Super-Resolution Upscale (256x256 -> 1024x1024)
    if enable_4x_upscale:
      final_img = upscale_to_1024(pil_img)
      res_label = "1024x1024 (4x AI Upscaled)"
    else:
      final_img = pil_img
      res_label = "256x256 (Native VAE Output)"

    # 5. Auto-save every generation to Google Drive
    safe_name = "_".join(prompt.lower().split()[:5])
    out_path = os.path.join(output_dir, f"{safe_name}_seed{int(seed)}.png")
    final_img.save(out_path)

    return final_img, f"Generated {res_label} | Saved to: {out_path}"
# Build Gradio Interface
with gr.Blocks(theme=gr.themes.Soft(), title="Custom DiT Image Studio") as demo:
    gr.Markdown("## Custom Rectified Flow DiT Image Studio (1024×1024)")
    gr.Markdown("Powered by your scratch-built **Text Brain**, **Diffusion Transformer**, **Rectified Flow Pathfinder**, and **4× Swin2SR Upscaler**.")

    with gr.Row():
      with gr.Column(scale=1):
        prompt_input = gr.Textbox(
            label="Prompt",
            placeholder="a detailed realistic photograph of a red rose with morning dew...",
            value="a detailed realistic photograph of a mountain landscape at sunset",
            lines=3
        )
        steps_slider = gr.Slider(minimum=10, maximum=60, value=35, step=5, label="Rectified Flow Steps")
        cfg_slider = gr.Slider(minimum=1.0, maximum=10.0, value=5.5, step=0.5, label="CFG Prompt Guidance Scale")
        seed_input = gr.Number(value=101, label="Random Seed", precision=0)
        upscale_checkbox = gr.Checkbox(value=True, label="Enable 4x AI Super-Resolution (256x256 -> 1024x1024)")
        generate_btn = gr.Button("Generate Image", variant="primary")

     with gr.Column(scale=1):
      output_image = gr.Image(label="Generated Output", type="pil")
      status_text = gr.Textbox(label="Status & Drive Save Path", interactive=False)

    generate_btn.click(
        fn=studio_generate,
        inputs=[prompt_input, steps_slider, cfg_slider, seed_input, upscale_checkbox],
        outputs=[output_image, status_text]
                                                                                    )

demo.launch(share=True, debug=False)
          
