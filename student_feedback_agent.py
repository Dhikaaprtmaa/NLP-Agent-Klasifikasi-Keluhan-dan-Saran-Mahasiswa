import json
import os
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
from transformers import pipeline


class StudentFeedbackNLPAgent:
    DEFAULT_LABELS = ["Fasilitas", "Akademik", "Administrasi", "Saran Umum"]

    UNIT_ROUTING = {
        "Fasilitas": ("Bagian Sarana & Prasarana (Sarpras)", "Sedang"),
        "Akademik": ("Bagian Akademik & Dosen Wali", "Sedang"),
        "Administrasi": ("Loket Layanan Terpadu / Kemahasiswaan", "Tinggi"),
        "Saran Umum": ("Tim Pengembangan & Humas Kampus", "Rendah"),
    }

    URGENT_KEYWORDS = [
        "mati", "rusak", "error", "meledak", "bocor", "bahaya",
        "deadline", "mendesak", "darurat", "tidak bisa login", "hilang",
    ]

    def __init__(
        self,
        model_name: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        intents_path: str = "intents.json",
        device: int = -1,
    ):
        self.model_name = model_name
        self.intents_path = intents_path
        self.intents = self._load_intents(intents_path)
        self.classifier = pipeline(
            task="zero-shot-classification",
            model=self.model_name,
            device=device,
        )

    @staticmethod
    def _load_intents(path: str) -> List[Dict[str, Any]]:
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f).get("intents", [])

    def _detect_priority(self, text: str, base_priority: str) -> str:
        text_lower = text.lower()
        return "Tinggi" if any(kw in text_lower for kw in self.URGENT_KEYWORDS) else base_priority

    def _match_intent_response(self, category: str) -> str:
        cat_lower = category.lower()
        for item in self.intents:
            tag = str(item.get("tag", "")).lower()
            if tag == cat_lower or cat_lower in tag or tag in cat_lower:
                responses = item.get("responses", [])
                if responses:
                    return responses[0]
        return "Aspirasi Anda telah dicatat dan diteruskan ke unit terkait."

    def classify(self, text: str, candidate_labels: List[str] = None) -> Dict[str, Any]:
        labels = candidate_labels or self.DEFAULT_LABELS
        output = self.classifier(
            text,
            candidate_labels=labels,
            hypothesis_template="Pesan mahasiswa ini termasuk kategori {}.",
            multi_label=False,
        )
        top_label = output["labels"][0]
        top_score = float(output["scores"][0])
        unit, base_priority = self.UNIT_ROUTING.get(top_label, ("Layanan Kemahasiswaan", "Sedang"))

        return {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "teks_pesan": text,
            "prediksi_kategori": top_label,
            "confidence": round(top_score, 4),
            "prioritas": self._detect_priority(text, base_priority),
            "unit_tujuan": unit,
            "respon_agent": self._match_intent_response(top_label),
            "all_scores": {
                lbl: round(float(scr), 4)
                for lbl, scr in zip(output["labels"], output["scores"])
            },
        }

    def batch_classify(self, texts: List[str]) -> pd.DataFrame:
        return pd.DataFrame([self.classify(t) for t in texts])
