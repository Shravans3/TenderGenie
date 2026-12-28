import json
import matplotlib.pyplot as plt

INPUT_FILE = "TASK9/results/grpo_reward_history.json"
OUTPUT_FILE = "TASK9/plots/grpo_mean_reward.png"

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    history = json.load(file)

if not history:
    raise ValueError("No reward values found in training history.")

steps = [item["step"] for item in history]
rewards = [item["mean_reward"] for item in history]

plt.figure(figsize=(8, 5))
plt.plot(steps, rewards, marker="o")

plt.title("GRPO Mean Reward During Training")
plt.xlabel("Training Step")
plt.ylabel("Mean Reward")

plt.xticks(steps)
plt.ylim(0, 1.1)
plt.grid(True)

plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
plt.show()

print("Reward plot saved:", OUTPUT_FILE)
