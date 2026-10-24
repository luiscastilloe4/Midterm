"""Cliente mínimo para llama.cpp server (sin dependencias externas).

Arranque sugerido del servidor (un solo slot = una sola caché):
    llama-server -m <modelo>.gguf --parallel 1 --ctx-size 4096 --port 8080

Se manda el prompt como lista de ids de token, así el servidor ve exactamente
los mismos tokens que el trie. Verifiquen en la primera corrida los nombres de
los campos de `timings` con su versión de llama.cpp.
"""
import json
import time
import urllib.request


class LlamaClient:
    def __init__(self, url="http://127.0.0.1:8080", seed=42, n_predict=32):
        self.url, self.seed, self.n_predict = url.rstrip("/"), seed, n_predict

    def _post(self, path, payload):
        req = urllib.request.Request(self.url + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read())

    def tokenize(self, text):
        return self._post("/tokenize", {"content": text})["tokens"]

    def complete(self, tokens):
        """Devuelve texto, tokens de prompt procesados y tiempos medidos."""
        t0 = time.perf_counter()
        out = self._post("/completion", {
            "prompt": [int(t) for t in tokens],
            "n_predict": self.n_predict,
            "temperature": 0.0,
            "seed": self.seed,
            "cache_prompt": True,
            "stop": ["\n"],
        })
        timings = out.get("timings", {})
        return {
            "text": out.get("content", "").strip(),
            "prompt_procesados": timings.get("prompt_n"),       # tokens recalculados
            "prompt_ms": timings.get("prompt_ms"),
            "tokens_en_cache": out.get("tokens_cached"),
            "pared_ms": 1000 * (time.perf_counter() - t0),
        }
