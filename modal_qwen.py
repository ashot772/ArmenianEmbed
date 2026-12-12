
import modal

app = modal.App("armenian-embed-qwen")

MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers>=4.51.0",
        "accelerate",
        "fastapi[standard]",
    )
)

cache_volume = modal.Volume.from_name("armenian-embed-cache")

_model = None
_tokenizer = None


@app.function(
    image=image,
    gpu="T4",
    timeout=600,
    scaledown_window=60,
    volumes={
        "/root/.cache/huggingface": cache_volume,
    },
)
@modal.fastapi_endpoint(method="POST", docs=True)
def generate(data: dict):
    global _model, _tokenizer

    question = data.get("question", "").strip()
    context = data.get("context", "").strip()

    if not question:
        return {"error": "Question is required"}

    # Determine operating mode
    use_rag = bool(context)

    if _model is None:
        import torch
        from transformers import (
            AutoTokenizer,
            AutoModelForCausalLM,
        )

        print("Loading Qwen model...")

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16,
            device_map="auto",
        )

        print("Qwen model loaded.")

    if use_rag:
        system_prompt = (
            "Դու Հայաստանի Հանրապետության հարկային օրենսգրքի օգնականն ես։ "
            "Պատասխանիր միայն տրամադրված համատեքստի հիման վրա։ "
            "Մի հորինիր օրենքներ կամ փաստեր։ "
            "Եթե պատասխանը համատեքստում չկա, ազնվորեն ասա դա։ "
            "Պատասխանիր հստակ և գրագետ հայերենով։"
        )

        user_prompt = (
            f"ՀԱՄԱՏԵՔՍՏ:\n{context}\n\n"
            f"ՀԱՐՑ:\n{question}\n\n"
            "Պատասխանիր՝ հիմնվելով միայն համատեքստի վրա։"
        )

    else:
        system_prompt = (
            "Դու օգտակար AI օգնական ես։ "
            "Պատասխանիր օգտատիրոջ հարցին քո նախնական գիտելիքների հիման վրա։ "
            "Պատասխանիր հստակ և գրագետ հայերենով։ "
            "Եթե վստահ չես պատասխանի ճշտության մեջ, նշիր այդ մասին։ "
            "Մի ներկայացրու ենթադրությունները որպես հաստատված փաստեր։"
        )

        user_prompt = question

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    prompt = _tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = _tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=6000,
    ).to(_model.device)

    import torch

    with torch.inference_mode():
        outputs = _model.generate(
            **inputs,
            max_new_tokens=400,
            do_sample=False,
            repetition_penalty=1.05,
        )

    answer_tokens = outputs[0][inputs.input_ids.shape[1]:]

    answer = _tokenizer.decode(
        answer_tokens,
        skip_special_tokens=True,
    ).strip()

    return {
        "answer": answer,
        "model": MODEL_NAME,
        "mode": "with_rag" if use_rag else "without_rag",
    }
