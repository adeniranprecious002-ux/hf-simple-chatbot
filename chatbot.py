# Step 2-4: imports, model choice, load model + tokenizer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "facebook/blenderbot-400M-distill"
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)   # downloads on first run
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Step 5.1: conversation memory
conversation_history = []
print("Chatbot ready! (type 'exit' to quit)\n")

# Step 6: the loop (contains steps 5.2 - 5.7)
while True:
    conversation_history = conversation_history[-6:]        # keep last few turns
    history_string = "\n".join(conversation_history)        # 5.2 encode history

    input_text = input("> ")                                # 5.3 get user prompt
    if input_text.lower() == "exit":
        break

    prompt = history_string + f"\nUser: {input_text}\nBot:" # 5.4 build + tokenize
    inputs = tokenizer(prompt, return_tensors="pt",
                       truncation=True, max_length=512)

    outputs = model.generate(                               # 5.5 generate
        **inputs,
        max_new_tokens=60,
        no_repeat_ngram_size=3,
        repetition_penalty=1.3,
        do_sample=True,
        temperature=0.6,
        top_p=0.85,
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()  # 5.6
    print("Bot:", response)

    conversation_history.append(f"User: {input_text}")      # 5.7 update history
    conversation_history.append(f"Bot: {response}")