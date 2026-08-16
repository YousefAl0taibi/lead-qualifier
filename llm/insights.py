from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


class InsightGenerator:

    def __init__(self):
        model_name = "Qwen/Qwen2.5-0.5B-Instruct"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
        )

    def build_messages(self, lead_row, score):

        occupation = lead_row.get("What is your current occupation", "unknown")
        source = lead_row.get("Lead Source", "unknown")
        activity = lead_row.get("Last Activity", "unknown")
        time_spent = lead_row.get("Total Time Spent on Website", 0)
        priority = "high" if score >= 70 else "medium" if score >= 40 else "low"

        system = (
            "You are a sales assistant. Given a lead's data, reply with exactly two short lines:\n"
            "Summary: <one sentence describing the lead>\n"
            "Action: <one clear next step for the sales rep>"
        )
        user = (
            f"Lead score: {score}/100 ({priority} priority). "
            f"Source: {source}. Occupation: {occupation}. "
            f"Last activity: {activity}. Time on website: {time_spent} seconds."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def generate(self, lead_row, score):
        messages = self.build_messages(lead_row, score)
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        output_ids = self.model.generate(**inputs, max_new_tokens=100, do_sample=False)
        response = self.tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()

        priority = "High" if score >= 70 else "Medium" if score >= 40 else "Low"
        return {
            "score": int(score),
            "priority": priority,
            "recommendation": response, 
        }