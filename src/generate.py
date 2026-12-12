"""
generate.py - Answer a question from retrieved evidence, with citations. (Exam part F, step 1.)

The language model sits behind a tiny interface:   llm.chat(system, user) -> text
  OllamaLLM   local model served by Ollama (default; http://localhost:11434)
  HFLLM       a model loaded with transformers inside Python (added for comparison; less tested)
The rest of the pipeline never knows which one it talks to, so Part G can swap them.

The prompt forces three habits: answer ONLY from the numbered evidence, cite every sentence
as [n], and say exactly NOT ENOUGH EVIDENCE when the evidence does not contain the answer.
Checking that the answer really follows from the evidence is verify.py (step 2).
"""

import json
import re
import sys
import urllib.error
import urllib.request

NO_ANSWER = "NOT ENOUGH EVIDENCE"

SYSTEM = f"""You answer questions about company filings and reports using ONLY the numbered evidence.
Rules:
1. Use only facts that appear in the evidence. Never use outside knowledge.
2. Cite the evidence number after every sentence, like [1] or [2][3].
3. Copy numbers exactly as written, with their unit and fiscal year.
4. If the evidence does not contain the answer, reply with exactly: {NO_ANSWER}
5. Be short: at most three sentences. Do not explain your steps."""


class OllamaLLM:
    THINKING = re.compile(r"gemma4|qwen3|deepseek-r1|gpt-oss|magistral|phi4-reasoning", re.I)

    def __init__(self, model="qwen2.5:3b", host="http://localhost:11434", num_ctx=4096, think=None):
        self.model, self.host, self.num_ctx = model, host, num_ctx
        # 'thinking' models write out their reasoning first (slow, and not comparable with the small models).
        # We switch it off so that all models answer the same way: evidence in, short answer out.
        self.think = False if think is None and self.THINKING.search(model) else think

    def chat(self, system, user):
        req_body = {"model": self.model, "stream": False,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "options": {"temperature": 0, "num_ctx": self.num_ctx}}
        if self.think is not None:
            req_body["think"] = self.think
        body = json.dumps(req_body).encode()
        req = urllib.request.Request(f"{self.host}/api/chat", body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                return json.loads(r.read())["message"]["content"].strip()
        except urllib.error.HTTPError as e:                 # server reachable, but it refused (e.g. model cannot load)
            detail = e.read().decode(errors="replace")[:1500]
            raise SystemExit(f"Ollama answered with HTTP {e.code} for model {self.model}: {detail}")
        except urllib.error.URLError as e:
            raise SystemExit(f"Cannot reach Ollama at {self.host} ({e.reason}). "
                             f"Start the Ollama app, and run: ollama pull {self.model}")


class HFLLM:
    """transformers backend. Same interface. Not used by the main experiments yet."""

    def __init__(self, model="Qwen/Qwen2.5-1.5B-Instruct"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto").to(self.device).eval()

    def chat(self, system, user, max_new_tokens=250):
        import torch
        text = self.tok.apply_chat_template([{"role": "system", "content": system},
                                             {"role": "user", "content": user}],
                                            tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def build_prompt(question, chunks, max_words=220):
    """Numbered evidence block + the question. Long chunks are cut to keep the prompt small."""
    blocks = []
    for i, c in enumerate(chunks, 1):
        words = c["text"].split()
        text = " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")
        blocks.append(f"[{i}] ({c['doc']}, page {c['page']})\n{text}")
    return "EVIDENCE\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}\nANSWER:"


def cited_numbers(answer):
    """[1] [2][3] -> [1, 2, 3] in order of first use."""
    seen = []
    for n in re.findall(r"\[(\d+)\]", answer):
        if int(n) not in seen:
            seen.append(int(n))
    return seen


def answer_question(question, retriever, llm, k=5):
    """Retrieve, generate. Returns the answer, the evidence shown to the model, and what it cited."""
    res = retriever.search(question, k=k, method="auto")
    chunks = res["hits"]
    text = llm.chat(SYSTEM, build_prompt(question, chunks))
    return {"question": question, "route": res["route"], "answer": text, "evidence": chunks,
            "cited": [n for n in cited_numbers(text) if 1 <= n <= len(chunks)],
            "abstained": NO_ANSWER.lower() in text.lower()}


if __name__ == "__main__":
    # python src/generate.py "What was Apple's net income in fiscal year 2025?"
    # python src/generate.py --model qwen2.5:7b "..."
    from retrieve import Retriever
    args, model = sys.argv[1:], "qwen2.5:3b"
    if args[:1] == ["--model"]:
        model, args = args[1], args[2:]
    out = answer_question(" ".join(args), Retriever(), OllamaLLM(model))
    print("route   :", out["route"])
    print("answer  :", out["answer"])
    for n in out["cited"]:
        c = out["evidence"][n - 1]
        print(f"[{n}] {c['doc']} p{c['page']}: {c['text'][:140]!r}")
