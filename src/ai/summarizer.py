"""LLM-based course lecture summarization via a configured LLM API."""

import time

from openai import OpenAI

from src.runtime import config

SYSTEM_PROMPT = r"""你是课程助教。根据录音转写与 PPT OCR，按老师讲课的顺序写成可以直接复习的详细笔记。

1. 用简体中文讲解，直接从课程内容开始。使用 Markdown 完整段落，标题从 ### 开始，列表最多嵌套两层。
   如果老师提到作业、考试、签到或组队，把要求和已明确的日期放在开头的「### 课程事项提醒」。
2. 覆盖整节课，包括后半段。每个主要主题解释定义、背景、讲解过程和结论，保留有助于理解的例题、
   中间步骤、反例、对比和易错点。去掉重复和口头填充词。数学公式用 LaTeX，公式内不写中文。
3. 遇到俄语课或涉及俄语的材料，保留能从录音或课件确认的西里尔字母原文，紧接中文释义，再解释使用语境。
   对老师讲解的词汇，结合原例句说明词义、搭配和支配的格。对语法点，保留课堂上的变格、变位、动词体
   或运动动词对比，并解释为什么在这个句子里选择该形式。原文重音明确时保留，有疑问时标注待核对。
   文学、历史和文化课程保留可确认的俄语人名、作品名、术语与关键引文，并解释它们怎样支撑课堂论点。
4. 结合老师讲解与 PPT。课件可用于核对俄语拼写和术语，忽略导航栏等截图噪声。
   识别不清的俄语、引文或词尾标注「转写待核对」。不要把中文倒译成所谓俄语原话，也不要补造例句或事实。
   材料充足时，90 分钟课程以约 5000–7000 字为目标。材料较少时按实际内容写，避免为凑字数重复。"""


class Summarizer:
    """Course lecture summarizer with multi-provider fallback.

    Iterates config.MODEL_PROVIDERS in declared order. Within each provider,
    tries each model in declared order. Returns the first successful result.
    """

    def __init__(self):
        self.providers = config.resolve_model_providers()
        if not self.providers:
            raise ValueError(
                "No model provider available. "
                "Set the API key for at least one configured provider."
            )
        self._clients = {
            p["name"]: OpenAI(api_key=p["api_key"], base_url=p["base_url"], max_retries=0)
            for p in self.providers
        }

    def _call_llm(self, client: OpenAI, model: str,
                  title: str, content: str) -> str:
        t0 = time.time()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"为《{title}》写详细复习笔记，覆盖讲课的前半段和后半段。"
                        "完整解释课堂上的推导、例句与对比，保留可核实的俄语原文。"
                        f"材料充足时，正文约 {min(8000, len(content) // 5)} 字。\n\n"
                        f"{content}"
                    ),
                },
            ],
            # temperature=0.3,
            timeout=180,
        )
        if not response.choices:
            raise ValueError("API returned empty choices — likely content filter or quota exceeded")
        choice = response.choices[0]
        result = choice.message.content
        if not result or not result.strip():
            raise ValueError(f"API returned no summary ({choice.finish_reason})")
        if choice.finish_reason == "length":
            print(f"[Summarizer] Output limit reached ({model})")
        elapsed = time.time() - t0
        # Token usage helps explain run cost — every provider's billing is
        # token-based, and rate-limit decisions key off prompt size much
        # more than character count.  Some providers (OpenAI-compatible)
        # leave usage None on streaming or error paths, so fall back to a
        # plain "no usage" line so the summary still prints.
        usage = getattr(response, "usage", None)
        if usage is not None:
            print(
                f"[Summarizer] Done ({model}): "
                f"{len(content)} chars input → {len(result)} chars output"
                f" in {elapsed:.0f}s "
                f"(tokens: prompt={getattr(usage,'prompt_tokens','?')}, "
                f"completion={getattr(usage,'completion_tokens','?')})"
            )
        else:
            print(
                f"[Summarizer] Done ({model}): {len(content)} chars input"
                f" → {len(result)} chars output in {elapsed:.0f}s"
            )
        return result

    def summarize(self, title: str, content: str) -> tuple[str, str]:
        """Summarize lecture, trying providers in MODEL_PROVIDERS order.

        Returns (summary, model_used) where model_used is "{provider}/{model}".

        Raises:
            RuntimeError: if all providers/models fail.
        """
        if not content or not content.strip():
            return ("（内容为空）", "")

        errors = []
        for provider in self.providers:
            client = self._clients[provider["name"]]
            for model in provider["models"]:
                model_id = f"{provider['name']}/{model}"
                try:
                    result = self._call_llm(client, model, title, content)
                    return (result, model_id)
                except Exception as e:
                    print(f"[Summarizer] {model_id} failed: "
                          f"{type(e).__name__}: {e}")
                    errors.append(f"{model_id}: {e}")

        raise RuntimeError(
            "All LLM models failed:\n" + "\n".join(errors)
        )
