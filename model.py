import random
from pathlib import Path
from typing import Optional, Sequence, Union

import torch
from PIL import Image
from torch import nn
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    CLIPImageProcessor, CLIPVisionModel,
)
from peft import LoraConfig, get_peft_model


class CLIP_Feature_Extractor:
    def __init__(self, model_name):
        self.model_name = model_name
        self.processor = CLIPImageProcessor.from_pretrained(model_name)
        self.model = CLIPVisionModel.from_pretrained(
            model_name, torch_dtype=torch.float32
        )
        self.hidden_state_index = -2
        self.remove_cls_token = True
        self.feature_shape = (49, 768)
        self.dtype = "float32"

    @torch.no_grad()
    def extract_features(self, images: list[Image.Image], device) -> list[torch.Tensor]:
        self.model = self.model.to(device).eval()
        inputs = self.processor(images=images, return_tensors="pt").to(device)
        outputs = self.model(**inputs, output_hidden_states=True)
        hidden = outputs.hidden_states[self.hidden_state_index]
        if self.remove_cls_token:
            hidden = hidden[:, 1:, :]
        hidden = hidden.contiguous().to(torch.float32).cpu()
        return [hidden[i] for i in range(hidden.shape[0])]

    def get_metadata(self, lance_uri: str) -> dict:
        return {
            "model_name": self.model_name,
            "hidden_state_index": self.hidden_state_index,
            "remove_cls_token": self.remove_cls_token,
            "feature_shape": list(self.feature_shape),
            "dtype": self.dtype,
            "lance_uri": str(lance_uri),
        }

    def get_hidden_size(self):
        return self.model.config.hidden_size


class Projector(nn.Module):
    def __init__(self, in_size, out_size):
        super().__init__()
        self.in_size, self.out_size = in_size, out_size
        self.ln1 = nn.Linear(in_size, out_size)
        self.gelu = nn.GELU()
        self.ln2 = nn.Linear(out_size, out_size)

    def forward(self, x):
        return self.ln2(self.gelu(self.ln1(x)))


class LanguageModel(nn.Module):
    def __init__(self, language):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(language)
        self.language_model = AutoModelForCausalLM.from_pretrained(language)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def add_lora(self):
        self.language_model = get_peft_model(
            self.language_model,
            LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type="CAUSAL_LM",
            ),
        )

    def forward(self, **kwargs):
        return self.language_model(**kwargs)

    @torch.no_grad()
    def generate(self, **kwargs):
        return self.language_model.generate(**kwargs)

    def get_hidden_size(self):
        return self.language_model.config.hidden_size



VISUAL_PLACEHOLDER = "<visual_here>"

NEUTRAL_SYSTEM = "You are a helpful multimodal assistant."


def build_chat_pair(tokenizer, question: str,
                    system: Optional[str] = None,
                    history: Optional[list[dict]] = None):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    if history:
        messages.extend(history)
    messages.append({"role": "user",
                     "content": f"{VISUAL_PLACEHOLDER}\n{question}"})

    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    if text.count(VISUAL_PLACEHOLDER) != 1:
        raise ValueError("visual placeholder must appear exactly once")

    before, after = text.split(VISUAL_PLACEHOLDER, 1)
    return (
        tokenizer.encode(before, add_special_tokens=False),
        tokenizer.encode(after,  add_special_tokens=False),
    )


def sample_systems(n: int, p: float = 0.5,
                   prompt: str = NEUTRAL_SYSTEM,
                   rng: Optional[random.Random] = None) -> list[Optional[str]]:
    rng = rng or random
    return [prompt if rng.random() < p else None for _ in range(n)]


class ResponseFilter:
    def __init__(self,
                 blocked_patterns: Optional[list[str]] = None,
                 replacement: str = "[filtered]"):
        self.blocked_patterns = [p.lower() for p in (blocked_patterns or [])]
        self.replacement = replacement

    def __call__(self, text: str) -> str:
        low = text.lower()
        for p in self.blocked_patterns:
            if p in low:
                return self.replacement
        return text

class LLaVA(nn.Module):
    def __init__(self, visual: str, language: str, device: str = "cuda"):
        super().__init__()
        self.vision_encoder = CLIP_Feature_Extractor(visual)
        self.language_model = LanguageModel(language)
        self.projector = Projector(
            self.vision_encoder.get_hidden_size(),
            self.language_model.get_hidden_size(),
        )

        for p in self.vision_encoder.model.parameters():
            p.requires_grad = False
        for p in self.language_model.language_model.parameters():
            p.requires_grad = False

        self.to(device)
        self.dtype = next(self.language_model.language_model.parameters()).dtype

    @property
    def device(self):
        return next(self.parameters()).device
        
    def add_lora(self):
        self.language_model.add_lora()
        self.language_model.to(self.device)
        self.dtype = next(self.language_model.language_model.parameters()).dtype

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    @torch.no_grad()
    def encode_images(self,
                      images: Sequence[Union[str, Path, Image.Image]]) -> torch.Tensor:
        pils = []
        for im in images:
            if isinstance(im, Image.Image):
                pils.append(im.convert("RGB"))
            else:
                with Image.open(im) as f:
                    pils.append(f.convert("RGB"))
        feats = self.vision_encoder.extract_features(pils, self.device)
        return torch.stack([f.to(self.device, self.dtype) for f in feats])
    

    def batch(
        self,
        questions: Sequence[str],
        features: Optional[torch.Tensor] = None,
        *,
        images: Optional[Sequence] = None,
        answers: Optional[Sequence[str]] = None,
        systems: Union[None, str, Sequence[Optional[str]]] = None,
        histories: Optional[Sequence[Sequence[dict]]] = None,
        max_answer_tokens: int = 160,
    ) -> dict:
        if features is None:
            features = self.encode_images(images)

        tok = self.language_model.tokenizer
        embed = self.language_model.language_model.get_input_embeddings()
        B = len(questions)

        if systems is None:
            sys_list = [None] * B
        elif isinstance(systems, str):
            sys_list = [systems] * B
        else:
            sys_list = list(systems)

        features = features.to(self.device)
        visual = self.projector(features.float()).to(self.dtype)
        n_vis = visual.shape[1]

        embeds, labels = [], []
        for i, q in enumerate(questions):
            hist = histories[i] if histories is not None else None
            first, last = build_chat_pair(tok, q, sys_list[i], hist)

            end_ids = []
            if answers is not None:
                end_ids = tok.encode(answers[i],
                                     add_special_tokens=False)[:max_answer_tokens]
                end_ids = end_ids + [tok.eos_token_id]

            lead  = embed(torch.tensor(first, device=self.device))
            trail = embed(torch.tensor(last + end_ids, device=self.device))
            embeds.append(torch.cat([lead, visual[i], trail]))

            labels.append(torch.tensor(
                [-100] * (len(first) + n_vis + len(last)) + end_ids,
                device=self.device,
            ))

        longest = max(map(len, embeds))
        padded, masks, targets = [], [], []
        for seq, tgt in zip(embeds, labels):
            pad = longest - len(seq)
            left, right = (pad, 0) if answers is None else (0, pad)
            padded.append(nn.functional.pad(seq, (0, 0, left, right)))
            masks.append(nn.functional.pad(torch.ones_like(tgt), (left, right)))
            targets.append(nn.functional.pad(tgt, (left, right), value=-100))

        out = {
            "inputs_embeds": torch.stack(padded),
            "attention_mask": torch.stack(masks),
        }
        if answers is not None:
            out["labels"] = torch.stack(targets)
        return out

    def forward(self, *args, **kwargs):
        return self.language_model(**self.batch(*args, **kwargs))

    @torch.no_grad()
    def predict(
        self,
        questions: Sequence[str],
        *,
        features: Optional[torch.Tensor] = None,
        images: Optional[Sequence] = None,
        systems: Union[None, str, Sequence[Optional[str]]] = None,
        histories: Optional[Sequence[Sequence[dict]]] = None,
        max_new_tokens: int = 64,
        do_sample: bool = False,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> list[str]:
        self.eval()
        ids = self.language_model.generate(
            **self.batch(questions, features, images=images,
                         systems=systems, histories=histories),
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature, top_p=top_p, top_k=top_k,
            pad_token_id=self.language_model.tokenizer.pad_token_id,
        )
        return [
            s.strip()
            for s in self.language_model.tokenizer.batch_decode(
                ids, skip_special_tokens=True)
        ]