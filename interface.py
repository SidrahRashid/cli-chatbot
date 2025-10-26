# interface.py

import argparse
import torch
from model_loader import load_model
from chat_memory import ChatMemory

def sanitize_output(decoded: str, prompt: str) -> str:
    """
    Keep only first line of generated output and trim whitespace.
    If model echoes the prompt, try to remove the prompt portion.
    """
    text = decoded.strip()
    if prompt and text.startswith(prompt):
        text = text[len(prompt):].strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[0] if lines else text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="google/flan-t5-small", help="Hugging Face model id")
    parser.add_argument("--window", type=int, default=3, help="Sliding memory window (turns)")
    parser.add_argument("--gpu", action="store_true", help="Use GPU if available")
    parser.add_argument("--max-new-tokens", type=int, default=40, help="Max tokens to generate")
    parser.add_argument("--do-sample", action="store_true", help="Enable sampling (stochastic). Default is greedy.")
    args = parser.parse_args()

    model, tokenizer, device = load_model(model_name=args.model, use_gpu=args.gpu)
    memory = ChatMemory(window_size=args.window)

    print("\ Simple CLI Chatbot (Hugging Face)")
    print("Type your message and press Enter. Type /exit to quit.\n")

    try:
        while True:
            user_input = input("User: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("/exit", "/quit"):
                print("Exiting chatbot. Goodbye!")
                break

            prompt = memory.get_prompt(next_user=user_input)

            # Tokenize prompt and run generation
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)

            gen_kwargs = {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": bool(args.do_sample),
            }
            if args.do_sample:
                gen_kwargs.update({"temperature": 0.7, "top_p": 0.9})

            with torch.no_grad():
                output_ids = model.generate(**inputs, **gen_kwargs)

            decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
            bot_reply = sanitize_output(decoded, prompt)

            print(f"Bot: {bot_reply}\n")

            memory.add_turn(user_input, bot_reply)

    except KeyboardInterrupt:
        print("\nInterrupted. Exiting chatbot. Goodbye!")

if __name__ == "__main__":
    main()
