"""Test all imports"""
import sys
import os

# Add to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("Testing imports...")

try:
    from models.seq2seq import Seq2SeqAttention
    print("✓ Seq2SeqAttention imported successfully")
except Exception as e:
    print(f"✗ Failed to import Seq2SeqAttention: {e}")

try:
    from models.attention import BahdanauAttention, LuongAttention
    print("✓ Attention mechanisms imported successfully")
except Exception as e:
    print(f"✗ Failed to import attention: {e}")

try:
    from models.baseline import VanillaLSTM, ARIMABaseline
    print("✓ Baseline models imported successfully")
except Exception as e:
    print(f"✗ Failed to import baselines: {e}")

print("\nAll tests completed!")