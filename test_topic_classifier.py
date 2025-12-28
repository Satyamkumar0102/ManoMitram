# test_topic_classifier.py
from topic_classifier import classify_text

tests = [
    "I am very stressed about exams tomorrow",
    "My heart races and I can't breathe",
    "I feel so sad and hopeless lately",
    "I had a fight with my friend and feel betrayed",
    "I want to end my life"
]

for t in tests:
    print(t, " -> ", classify_text(t))
