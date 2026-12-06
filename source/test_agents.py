"""
test_agents.py — Tests des 3 agents via Ollama (100% local, gratuit)

Usage:
    python test_agents.py                   # Tous les cas
    python test_agents.py --case 1          # Un seul cas
    python test_agents.py --case 1 --verbose
"""

import os
import json
import argparse
import hashlib
import requests
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL   = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")

# ── Appel Ollama ───────────────────────────────────────────────────────────────

def call_ollama(system_prompt: str, user_message: str, agent_name: str, verbose=False) -> dict:
    """Appelle Ollama en mode chat et retourne le JSON parsé."""
    if verbose:
        print(f"\n{'='*50}\n  [{agent_name}] Appel Ollama ({OLLAMA_MODEL})\n{'='*50}")

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system",    "content": system_prompt.strip()},
            {"role": "user",      "content": user_message}
        ],
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 2000}
    }

    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload,
            timeout=180   # Ollama peut être lent selon votre machine
        )
        resp.raise_for_status()
        raw = resp.json()["message"]["content"].strip()

        # Nettoyer markdown si présent
        if "```" in raw:
            parts = raw.split("```")
            for part in parts:
                cleaned = part.lstrip("json").strip()
                if cleaned.startswith("{"):
                    raw = cleaned
                    break

        # Trouver le JSON dans la réponse (Ollama parfois ajoute du texte avant)
        start = raw.find("{")
        end   = raw.rfind("}") + 1
        if start != -1 and end > start:
            raw = raw[start:end]

        parsed = json.loads(raw)
        if verbose:
            print(json.dumps(parsed, indent=2, ensure_ascii=False)[:600] + "...")
        return {"success": True, "output": parsed}

    except json.JSONDecodeError as e:
        print(f"  ⚠️  [{agent_name}] JSON invalide — fallback activé")
        return {"success": False, "error": str(e), "output": None, "raw": raw if 'raw' in dir() else ""}
    except Exception as e:
        print(f"  ❌ [{agent_name}] Erreur : {e}")
        return {"success": False, "error": str(e), "output": None}

# ── System Prompts ─────────────────────────────────────────────────────────────

PROMPT_ANALYZER = """
You are a static code analysis engine. Analyze the code and return ONLY a JSON object.
No explanation, no markdown, no text outside the JSON.

Return this exact schema:
{
  "language": "string",
  "smells": ["list of code smells found"],
  "cyclomatic_complexity": 1,
  "naming_violations": ["list of bad names"],
  "duplication_score": 0.0,
  "god_class_risk": false,
  "solid_violations": ["SRP", "OCP", "LSP", "ISP", "DIP"],
  "raw_metrics": {
    "lines_of_code": 0,
    "function_count": 0,
    "nesting_depth_max": 0
  }
}

Rules:
- cyclomatic_complexity = number of if/for/while/elif/and/or + 1
- duplication_score: 0.0 (none) to 1.0 (fully duplicated)
- Only list SOLID violations that are actually present
- Return ONLY the JSON, nothing else
"""

PROMPT_REVIEWER = """
You are a Senior Software Engineer reviewing student code. Be educational and constructive.
Return ONLY a JSON object with no text outside it.

Return this exact schema:
{
  "overall_comment": "2-3 sentence summary",
  "issues": [
    {
      "severity": "critical",
      "principle_violated": "SRP",
      "line_reference": "function name or line",
      "problem": "what is wrong",
      "suggestion": "how to fix it"
    }
  ],
  "positive_points": ["things done well"],
  "learning_resources": ["concepts to study"],
  "estimated_fix_effort": "low"
}

severity must be: critical, major, or minor
estimated_fix_effort must be: low, medium, or high
Return ONLY the JSON.
"""

PROMPT_OPTIMIZER = """
You are a refactoring expert. Return ONLY a JSON object with the refactored code and score.

Return this exact schema:
{
  "quality_score": 50,
  "score_breakdown": {
    "readability": 12,
    "maintainability": 12,
    "solid_compliance": 13,
    "naming_quality": 13
  },
  "refactored_code": "the complete improved code as a string",
  "changes_made": ["list of changes"],
  "human_review_required": false,
  "human_review_reason": ""
}

quality_score = sum of the 4 breakdown scores (each 0-25, total 0-100)
Set human_review_required=true if quality_score < 35
Return ONLY the JSON.
"""

# ── Fallbacks ──────────────────────────────────────────────────────────────────

def fallback_analysis(code: str, language: str) -> dict:
    lines  = code.split("\n")
    smells = []
    if any(len(l) > 100 for l in lines):
        smells.append("long_lines")
    funcs = [l.strip() for l in lines if l.strip().startswith("def ")]
    compl = sum(1 for l in lines if any(k in l for k in ["if ", "for ", "while ", "elif "])) + 1
    if compl > 10:
        smells.append("high_cyclomatic_complexity")
    return {
        "language": language, "smells": smells,
        "cyclomatic_complexity": compl,
        "naming_violations": [f.split("(")[0].replace("def ", "").strip() for f in funcs if len(f.split("(")[0]) < 4],
        "duplication_score": 0.0, "god_class_risk": len(funcs) > 8,
        "solid_violations": [], "raw_metrics": {"lines_of_code": len(lines), "function_count": len(funcs), "nesting_depth_max": 0},
        "_fallback": True
    }

def fallback_review() -> dict:
    return {
        "overall_comment": "Code reviewed with fallback mode. See analysis for details.",
        "issues": [{"severity": "major", "principle_violated": "Clean Code", "line_reference": "general",
                    "problem": "Code needs refactoring", "suggestion": "Apply SRP and use meaningful names"}],
        "positive_points": ["Code is syntactically valid"],
        "learning_resources": ["Clean Code by Robert Martin", "SOLID Principles"],
        "estimated_fix_effort": "medium", "_fallback": True
    }

def fallback_optimization(code: str) -> dict:
    return {
        "quality_score": 40,
        "score_breakdown": {"readability": 10, "maintainability": 10, "solid_compliance": 10, "naming_quality": 10},
        "refactored_code": code,
        "changes_made": ["Fallback mode — manual review recommended"],
        "human_review_required": True,
        "human_review_reason": "Optimizer could not parse response",
        "_fallback": True
    }

# ── Cas de test ────────────────────────────────────────────────────────────────

TEST_CASES = [
    {
        "name": "Cas 1 — God class + spaghetti",
        "language": "python",
        "code": """class App:
    def __init__(self):
        self.u = []
        self.o = []

    def f(self, x, y, z):
        if x > 0:
            if y != None:
                if z == 'admin':
                    for i in range(len(self.u)):
                        if self.u[i]['name'] == y:
                            self.u[i]['role'] = 'admin'
                            print("done")
                            return True
        return False

    def process_order(self, items, user, discount):
        total = 0
        for i in items:
            total = total + i['price'] * i['qty']
        if discount > 0:
            total = total - (total * discount / 100)
        self.o.append({'user': user, 'total': total})
        print("Order: " + str(total))
        return total"""
    },
    {
        "name": "Cas 2 — Magic numbers + noms obscurs",
        "language": "python",
        "code": """def calc(a, b, c, d, e):
    r = a * b
    if r > 9999:
        r = r * 0.85
    elif r > 4999:
        r = r * 0.90
    t = r + (r * c / 100)
    f = t - d
    if f < 0:
        f = 0
    x = f / e if e != 0 else 0
    return r, t, f, x

def p(lst):
    for i in range(0, len(lst)):
        print(str(i) + ": " + str(lst[i]['n']) + " -> " + str(lst[i]['v']))"""
    },
    {
        "name": "Cas 3 — Violation DRY (duplication)",
        "language": "python",
        "code": """def calculate_circle_area(radius):
    pi = 3.14159
    area = pi * radius * radius
    if area < 0:
        return 0
    return round(area, 2)

def calculate_sphere_volume(radius):
    pi = 3.14159
    area = pi * radius * radius
    volume = (4/3) * pi * radius * radius * radius
    if volume < 0:
        return 0
    return round(volume, 2)

def calculate_cylinder_volume(radius, height):
    pi = 3.14159
    area = pi * radius * radius
    if area < 0:
        return 0
    volume = area * height
    return round(volume, 2)"""
    },
    {
        "name": "Cas 4 — Code propre (référence positive)",
        "language": "python",
        "code": """from dataclasses import dataclass
import math

@dataclass
class Circle:
    radius: float

    def __post_init__(self):
        if self.radius <= 0:
            raise ValueError(f"Radius must be positive, got {self.radius}")

    @property
    def area(self) -> float:
        return math.pi * self.radius ** 2

    @property
    def circumference(self) -> float:
        return 2 * math.pi * self.radius"""
    },
    {
        "name": "Cas 5 — Violation SRP + couplage fort",
        "language": "python",
        "code": """import csv, json, sqlite3

def handle_student_data(filename):
    students = []
    if filename.endswith('.csv'):
        with open(filename) as f:
            reader = csv.DictReader(f)
            for row in reader:
                students.append(row)
    elif filename.endswith('.json'):
        with open(filename) as f:
            students = json.load(f)

    conn = sqlite3.connect('school.db')
    for s in students:
        conn.execute("INSERT INTO students VALUES (?, ?, ?)",
                     (s['name'], s['age'], s['grade']))
    conn.commit()

    passing = [s for s in students if int(s['grade']) >= 10]
    failing  = [s for s in students if int(s['grade']) < 10]
    print(f"Passing: {len(passing)}, Failing: {len(failing)}")

    with open('report.txt', 'w') as f:
        for s in passing:
            f.write(f"{s['name']}: PASS\\n")
        for s in failing:
            f.write(f"{s['name']}: FAIL\\n")"""
    },
]

# ── Pipeline complet ───────────────────────────────────────────────────────────

def run_pipeline(case: dict, verbose=False) -> dict:
    print(f"\n{'─'*55}")
    print(f"  🧪 {case['name']}")
    print(f"{'─'*55}")

    code     = case["code"]
    language = case["language"]
    code_hash = hashlib.md5(code.encode()).hexdigest()[:8]

    # Agent 1 — Analyzer
    print("  [1/3] Analyzer...")
    r1 = call_ollama(PROMPT_ANALYZER,
                     f"Analyze this {language} code:\n\n```{language}\n{code}\n```",
                     "ANALYZER", verbose)
    analysis = r1["output"] if r1["success"] else fallback_analysis(code, language)

    # Agent 2 — Reviewer
    print("  [2/3] Reviewer...")
    r2 = call_ollama(PROMPT_REVIEWER,
                     f"Review this {language} code for a student.\n\nCode:\n```{language}\n{code}\n```\n\nAnalysis report:\n{json.dumps(analysis, indent=2)}",
                     "REVIEWER", verbose)
    review = r2["output"] if r2["success"] else fallback_review()

    # Agent 3 — Optimizer
    print("  [3/3] Optimizer...")
    r3 = call_ollama(PROMPT_OPTIMIZER,
                     f"Refactor this {language} code.\n\nOriginal:\n```{language}\n{code}\n```\n\nAnalysis:\n{json.dumps(analysis, indent=2)}\n\nReview summary: {review.get('overall_comment','')}\nIssues count: {len(review.get('issues',[]))}",
                     "OPTIMIZER", verbose)
    optimization = r3["output"] if r3["success"] else fallback_optimization(code)

    score  = optimization.get("quality_score", 0)
    smells = len(analysis.get("smells", []))
    grade  = "A" if score>=80 else "B" if score>=65 else "C" if score>=50 else "D" if score>=35 else "F"
    hitl   = optimization.get("human_review_required", False)

    print(f"\n  📊 Score: {score}/100 (Grade {grade}) | Smells: {smells} | HITL: {'⚠️  OUI' if hitl else 'non'}")
    if hitl:
        print(f"  ⚠️  {optimization.get('human_review_reason','')}")

    return {
        "case": case["name"], "code_hash": code_hash,
        "status": "SUCCESS",
        "analysis": analysis, "review": review, "optimization": optimization,
        "final_score": score, "grade": grade
    }

# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tests agents SMA Clean Code (Ollama)")
    parser.add_argument("--case", type=int, help="Numéro du cas 1-5")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    print("=" * 55)
    print("  SMA Mentor Clean Code — Tests Agents (Ollama local)")
    print(f"  Modèle: {OLLAMA_MODEL} | {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 55)

    # Vérifier Ollama
    try:
        requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        print(f"  ✅ Ollama accessible sur {OLLAMA_URL}\n")
    except:
        print(f"  ❌ Ollama non accessible. Lancer: ollama serve")
        exit(1)

    cases = TEST_CASES
    if args.case:
        idx = args.case - 1
        if 0 <= idx < len(TEST_CASES):
            cases = [TEST_CASES[idx]]
        else:
            print(f"Cas {args.case} invalide. Choisir entre 1 et {len(TEST_CASES)}")
            exit(1)

    results  = []
    ok_count = 0
    for c in cases:
        res = run_pipeline(c, args.verbose)
        results.append(res)
        if res["status"] == "SUCCESS":
            ok_count += 1

    out_file = f"test_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*55}")
    print(f"  Résultats: {ok_count}/{len(cases)} réussis")
    print(f"  Logs sauvegardés: {out_file}")
    print("=" * 55)
