"""Question-only, answer-only and joint lexical controls. No text crosses the outer fit boundary."""
from src.common import CLARITY
from .linear import linear
from .splits import qe_fold

def main():
    for i in range(5):
        frames=qe_fold(i)
        for data in frames:
            assert data.label.equals(data.clarity_gold)
        for view in ("question","answer","qa"):
            linear(frames,CLARITY,f"fold{i}_lr_{view}",view,42)
if __name__=="__main__":
    main()
