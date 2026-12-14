import re
import glob
from pathlib import Path

def check_latex_dir(target_dir: str, exclude_patterns: list[str] = None):
    exclude_patterns = exclude_patterns or []
    all_tex = glob.glob(f"{target_dir}/**/*.tex", recursive=True)
    tex_files = [f for f in all_tex if not any(pat in f for pat in exclude_patterns)]
    bib_files = glob.glob(f"{target_dir}/**/*.bib", recursive=True)

    bib_keys = set()
    for bf in bib_files:
        with open(bf, "r", encoding="utf-8") as f:
            content = f.read()
            keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)", content)
            bib_keys.update(keys)

    labels = set()
    citations = set()
    refs = set()

    label_pat = re.compile(r"\\label\{([^}]+)\}")
    ref_pat = re.compile(r"\\(?:ref|eqref|autoref)\{([^}]+)\}")
    cite_pat = re.compile(r"\\(?:cite|citep|citet|citeauthor|citeyear)\{([^}]+)\}")

    for tf in tex_files:
        with open(tf, "r", encoding="utf-8") as f:
            lines = f.readlines()
        for line in lines:
            stripped = line.split("%")[0]
            for l in label_pat.findall(stripped):
                labels.add(l.strip())
            for r in ref_pat.findall(stripped):
                refs.add(r.strip())
            for c in cite_pat.findall(stripped):
                for single_cite in c.split(","):
                    if single_cite.strip():
                        citations.add(single_cite.strip())

    missing_cites = sorted([c for c in citations if c not in bib_keys])
    missing_refs = sorted([r for r in refs if r not in labels])

    print(f"=== Results for {target_dir} ===")
    print(f"Total bib entries: {len(bib_keys)}")
    print(f"Total citations: {len(citations)}")
    print(f"Missing citations ({len(missing_cites)}): {missing_cites}")
    print(f"Total labels: {len(labels)}")
    print(f"Total refs: {len(refs)}")
    print(f"Missing refs ({len(missing_refs)}): {missing_refs}")

if __name__ == "__main__":
    check_latex_dir("paper")
    print()
    check_latex_dir("acllatex", exclude_patterns=["acl_latex.tex", "acl_lualatex.tex"])
