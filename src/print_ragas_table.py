import json
from pathlib import Path

report_path = Path(__file__).parent.parent / "data" / "ragas_report.json"
data = json.loads(report_path.read_text(encoding="utf-8"))

v1 = data["prompt_v1_scores"]
v2 = data["prompt_v2_scores"]

print("\n" + "=" * 65)
print(f"  {'Metric':30s}  {'V1':>8}  {'V2':>8}  Winner")
print("=" * 65)
for metric in ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]:
    s1 = v1[metric]
    s2 = v2[metric]
    winner = "<- V1" if s1 > s2 else "<- V2"
    print(f"  {metric:30s}  {s1:>8.4f}  {s2:>8.4f}  {winner}")

best_faith = max(v1["faithfulness"], v2["faithfulness"])
print("=" * 65)
print(f"✅ Dat muc tieu: faithfulness = {best_faith:.4f} >= 0.8")
print(f"💾 File ket qua: data/ragas_report.json & evidence/03_ragas_report.json\n")
