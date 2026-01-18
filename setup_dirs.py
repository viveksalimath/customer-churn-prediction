# Make models directory structure
import os
from pathlib import Path

# Create necessary directories
directories = [
    'models',
    'logs',
    'data',
    'notebooks',
    'tests'
]

for directory in directories:
    Path(directory).mkdir(exist_ok=True)
    print(f"✓ {directory}")

print("\nDirectory structure created!")
