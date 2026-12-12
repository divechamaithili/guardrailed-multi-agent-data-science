from pathlib import Path
import subprocess
from PIL import Image, ImageDraw, ImageFont

frames = [
    ("01_title.png", "Guardrailed Multi-Agent Data Science\nTitanic survival classification"),
    ("02_guardrails.png", "Guardrails\nStratified split | Pipeline preprocessing | Honest holdout"),
    ("03_agents.png", "Specialized agents\nLoader -> Splitter -> Modeler -> Evaluator"),
    ("04_metrics.png", "Multi-metric validation\nBaseline + F1 + ROC-AUC + PR-AUC + Brier score"),
    ("05_result.png", "Final result\nGO: holdout locked, leakage probes passed\nSee artifacts/report.md"),
]
out=Path(__file__).parent
for name,text in frames:
    img=Image.new("RGB", (1280,720), "#0f172a")
    draw=ImageDraw.Draw(img)
    try: font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 48)
    except OSError: font=ImageFont.load_default()
    lines=text.splitlines()
    heights=sum(draw.textbbox((0,0), line, font=font)[3] for line in lines)+20*(len(lines)-1)
    y=(720-heights)//2
    for line in lines:
        box=draw.textbbox((0,0), line, font=font)
        draw.text(((1280-(box[2]-box[0]))//2,y), line, fill="white", font=font)
        y += box[3]-box[1]+20
    img.save(out/name)
listfile=out/"frames.txt"
listfile.write_text("\n".join(f"file '{out/name}'\nduration 4" for name,_ in frames)+f"\nfile '{out/frames[-1][0]}'\n")
subprocess.run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(listfile),"-vf","format=yuv420p","-movflags","+faststart",str(out/"explanation.mp4")], check=True)
print(out/"explanation.mp4")
