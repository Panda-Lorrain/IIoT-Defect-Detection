import os
from pathlib import Path

labels_dir = Path(r"E:\IIoT_Competition\01_data\augmented\labels")
fixed = 0
for label_file in labels_dir.rglob("*.txt"):
    lines = label_file.read_text().strip().split('\n')
    new_lines = []
    changed = False
    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
        cls = parts[0]
        try:
            cls_int = int(float(cls))
            if cls != str(cls_int):
                changed = True
                parts[0] = str(cls_int)
            new_lines.append(' '.join(parts))
        except ValueError:
            new_lines.append(line)
    if changed:
        label_file.write_text('\n'.join(new_lines) + '\n')
        fixed += 1

print(f"Fixed {fixed} label files")
