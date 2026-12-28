
import inspect
from trl import GRPOConfig, GRPOTrainer

print("GRPOConfig parameters:")
print(inspect.signature(GRPOConfig.__init__))

print("\nGRPOTrainer parameters:")
print(inspect.signature(GRPOTrainer.__init__))
