"""Appendix comparison tables (three tables: concentration, budget, value).

  python make_comparison_tables.py    # writes comparison_tables.tex
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parents[3] / "results"


def J(*p):
    return json.load(open(RES.joinpath(*p)))


C34 = J("matched_controls_main", "summary.json")
C40 = J("das_seeds_and_scrambled", "summary.json")["hypotheses"]
C44 = J("scrambled_target_das", "summary.json")["hypotheses"]
C44B = J("scrambled_target_das_codi_llama", "summary.json")["hypotheses"]
C47 = J("variance_subspaces", "summary.json")["codi"]["hypotheses"]
C47L = J("variance_subspaces", "summary.json")["llama"]["hypotheses"]
C48 = J("attack_derived_subspace", "summary.json")
C49 = J("cross_problem_transplant", "summary.json")
C50 = J("simcot_pipeline", "summary.json")["hypotheses"]
C51 = J("search_effort", "summary.json")
C53 = J("llama_routes", "summary.json")
C55 = J("logit_lens_controls", "summary.json")["hypotheses"]
BUDGETS = json.load(open(HERE.parent / "figures" / "data" / "route_budgets.json"))
ARM = {"C21": "GPT-2 Coconut × GSM8K, t2", "A2": "CODI-GPT-2 × GSM8K, t5", "L1": "Llama-1B Coconut × GSM8K, t1"}
ALPHA = 0.05
DAGGER = []


def est_tex(m, ci, scale=1.0, dec=2):
    f = lambda x: f"{x * scale:.{dec}f}".replace("-", "$-$")
    s = f"{m * scale:+.{dec}f}".replace("-", "$-$")
    return s + (f" [{f(ci[0])}, {f(ci[1])}]" if ci else "")


def supported(h):
    """The one-sided test supports the prediction: Holm p below 0.05 and both split means positive."""
    p = h.get("p_holm")
    return p is not None and p < ALPHA and (h.get("mean_test") or 0) > 0 and (h.get("mean_valid") or 0) > 0


def cell(h, scale=1.0, dec=2):
    if h is None:
        return "---"
    s = est_tex(h["mean"], h.get("ci"), scale, dec)
    if h.get("mean_test") is not None and h.get("mean_valid") is not None and (h["mean_test"] > 0) != (h["mean_valid"] > 0):
        s += "$^\\dagger$"
        DAGGER.append(h)
    return f"\\textbf{{{s}}}" if supported(h) else s


def desc(m, ci, scale=1.0, dec=3):
    return est_tex(m, ci, scale, dec)


def note(s):
    return f"\\emph{{{s}}}"


def row(label, cells):
    return f"{label} & " + " & ".join(cells) + " \\\\"


def block(title, ncol):
    return f"\\addlinespace[3pt]\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"


BOLD = "Bold: the one-sided test supports the prediction after Holm correction."


def table3():
    h34 = lambda a: C34["hypotheses"][f"C34X-H1 {a} ({ARM[a]}): excess concentration e(E1) > 0"]
    rnd = [J("attack_energy_in_das", "summary.json")["hypotheses"]["C21-H1: E1 attack energy in the value code > in a random 16-dim subspace"],
           J("codi_das_and_attacks", "summary.json")["hypotheses"]["C23-H1 A2 (CODI-GPT-2 × GSM8K): attack energy in value code > random 16-dim"],
           J("llama_das_and_attacks", "summary.json")["hypotheses"]["C27-H1: attack energy share in the value code > random 16-dim"]]
    e12 = lambda a: C34["descriptive"][a]["E1_minus_E2"]
    return ["\\begin{table*}[!tp]", "\\centering\\small", "\\setlength{\\tabcolsep}{4pt}",
            "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{6.0cm}ccc@{}}", "\\toprule",
            "DAS subspace's share of the edit's energy, minus & GPT-2 Coconut & CODI-GPT-2 & Llama-3.2-1B Coconut \\\\", "\\midrule",
            row("a random 16-dim subspace ($n$ = 198 / 257 / 192)", [cell(h) for h in rnd]),
            row("its matched controls: the excess ($n$ = 67 / 60 / 42)", [cell(h34(a)) for a in ARM]),
            row("controls matched in number-logit gain ($n$ = 69 / 60 / 47)",
                [cell(next(v for k, v in C55.items() if k.startswith(f"C55-HB {a} "))) for a in ARM]),
            block("Excess (DAS share minus matched-control share) of", 4),
            row("a DAS subspace retrained with a second seed ($n$ = 38)", [cell(C40["C40-H1 seed23: f(seed23) > f(GM of seed23)"]), "---", "---"]),
            row("a DAS subspace retrained with a third seed ($n$ = 39)", [cell(C40["C40-H1 seed24: f(seed24) > f(GM of seed24)"]), "---", "---"]),
            row("first-step minus later-step targets, no test ($n$ = 67 / 60)",
                [desc(e12("C21")["mean"], e12("C21")["ci"]), desc(e12("A2")["mean"], e12("A2")["ci"]), note("not run")]),
            row("DAS minus the top-16 principal axes ($n$ = --- / 60 / 39)",
                [note("not testable"), cell(C47["C47-H1-z (CODI-GPT-2): excess(code) > excess(pca_z)"]),
                 cell(C47L["C47-H1-z (Llama-1B Coconut): excess(code) > excess(pca_z)"])]),
            row("DAS minus the top-16 value-change axes ($n$ = --- / 60 / 35)",
                [note("not testable"), cell(C47["C47-H1-d (CODI-GPT-2): excess(code) > excess(pca_d)"]),
                 cell(C47L["C47-H1-d (Llama-1B Coconut): excess(code) > excess(pca_d)"])]),
            "\\bottomrule", "\\end{tabular}",
            "\\caption{\\textbf{Where the attacks concentrate (\\S\\ref{sec:concentration}).} Mean paired difference in the "
            "attack's energy share, with its 95\\% bootstrap interval over questions; $n$: questions per model. " + BOLD + "}",
            "\\label{tab:comparisons}", "\\end{table*}"]


def table4():
    lab = {"C21": "GPT-2 Coconut", "A2": "CODI-GPT-2", "L1": "Llama-3.2-1B Coconut"}
    pct = lambda x: f"{100 * x:.0f}\\%"
    L = ["\\begin{table*}[!tp]", "\\centering\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
         " & PGD steps & & \\multicolumn{2}{c}{Success at $\\eps = 0.4$} & Control route needed \\\\",
         "\\cmidrule(lr){4-5}",
         "Checkpoint & per budget & Questions & DAS route & Control route & larger / smaller budget \\\\",
         "\\midrule"]
    for a in ARM:
        v = BUDGETS[a]
        larger = v["n"] - v["paired"]["same"] - v["both_failed"]
        L.append(f"{lab[a]} & 20 & {v['n']} & {pct(v['success_at_0.4']['code'])} & {pct(v['success_at_0.4']['gain_matched'])} & "
                 f"{larger} / {v['paired']['cheaper']} \\\\")
    L.append("\\addlinespace[2pt]")
    for a in ["C21", "A2"]:
        d = C51["descriptive"][a]["k120"]
        L.append(f"{lab[a]} & 120 & {C51['gates'][a]['questions']} & {pct(d['success_at_0.4']['das'])} & {pct(d['success_at_0.4']['gm16'])} & "
                 f"{d['matched_dearer']} / {d['matched_cheaper']} \\\\")
    d = C53["part_b"]["descriptive"]["k120"]
    L.append(f"{lab['L1']} & 120 & {C53['part_b']['gates']['questions']} & {pct(d['success_at_0.4']['das'])} & "
             f"{pct(d['success_at_0.4']['gm16'])} & {d['matched_dearer']} / {d['matched_cheaper']}$^\\dagger$ \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{\\textbf{What the concentration buys: budget (\\S\\ref{sec:budget}).} Searches confined to the DAS "
          "subspace and to its matched controls, on the same questions. Success at $\\eps = 0.4$ is the reference point of "
          "Figure~\\ref{fig:budget}; the last column compares, per question, the smallest budget at which each route "
          "reached the target. "
          "$^\\dagger$See the notes in Appendix~\\ref{app:stats}.}",
          "\\label{tab:cmp_budget}", "\\end{table*}"]
    return L


def table5():
    keys = ["gpt2", "codi", "llama"]
    h48 = lambda k, i: C48[k]["hypotheses"][{1: "C48-H1: IIA(atk) > IIA(random)", 2: "C48-H2: IIA(atk) > IIA(pca_d)"}[i]]
    h49 = lambda k, i: C49[k]["hypotheses"][{1: "C49-H1: compose(das) > compose(random), alt",
                                             2: "C49-H2: compose(das) > copy(das), alt",
                                             3: "C49-H3: compose(atk) > compose(random), alt"}[i]]
    s50 = lambda pre: next(v for k, v in C50.items() if k.startswith(pre))
    pp = dict(scale=100, dec=1)
    return ["\\begin{table*}[!tp]", "\\centering\\small", "\\setlength{\\tabcolsep}{3pt}",
            "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{4.3cm}cccc@{}}", "\\toprule",
            " & GPT-2 Coconut & CODI-GPT-2 & Llama-3.2-1B Coconut & CODI-GPT-2 + SIM-CoT \\\\", "\\midrule",
            block("Swap within a question: interchange accuracy (points; $n$ = 241 / 265 / 235 / 258)", 5),
            row("attack-derived minus random", [cell(h48(k, 1), **pp) for k in keys] + [cell(s50("C50-H2"), **pp)]),
            row("attack-derived minus value-change axes", [cell(h48(k, 2), **pp) for k in keys] + [cell(s50("C50-H3"), **pp)]),
            block("Transplant from an unrelated problem: computing with the donor's value (points; $n$ = 214 / 229 / 200 / 232)", 5),
            row("DAS minus random", [cell(h49(k, 1), **pp) for k in keys] + [cell(s50("C50-H4"), **pp)]),
            row("DAS minus copying the donor's answer", [cell(h49(k, 2), **pp) for k in keys] + [cell(s50("C50-H5"), **pp)]),
            row("attack-derived minus random", [cell(h49(k, 3), **pp) for k in keys] + [cell(s50("C50-H6"), **pp)]),
            block("DAS trained on scrambled targets", 5),
            row("slope of the excess on interchange accuracy ($n$ = 40 / 60 / 48)",
                [cell(C44["C44-H1: slope of excess-over-own-GM on IIA > 0"])]
                + [cell(C44B[f"C44B-H1-{m}: slope of excess-over-own-GM on IIA > 0"]) for m in ["codi", "llama"]] + [note("not run")]),
            row("slope of the raw share on interchange accuracy ($n$ = 198 / 257 / 192)",
                [cell(C44["C44-H2: slope of raw energy share on IIA > 0"])]
                + [cell(C44B[f"C44B-H2-{m}: slope of raw energy share on IIA > 0"]) for m in ["codi", "llama"]] + [note("not run")]),
            row("share: correct-target minus fully scrambled DAS ($n$ = 198)",
                [cell(C40["C40-H2 b: f(orig) > f(scram)"]), "---", "---", note("not run")]),
            "\\bottomrule", "\\end{tabular}",
            "\\caption{\\textbf{Whether the subspace carries the value (\\S\\ref{sec:fidelity}).} Mean paired difference "
            "(percentage points) or mean per-question slope, with its 95\\% bootstrap interval over questions; an interval "
            "below zero is an effect opposite to the prediction. " + BOLD
            + (" $^\\dagger$The two replication splits differ in sign." if DAGGER else "") + "}",
            "\\label{tab:cmp_value}", "\\end{table*}"]


def main():
    t3, t4, t5 = table3(), table4(), table5()
    L = ["% Generated by make_comparison_tables.py; do not edit by hand."] + t3 + [""] + t4 + [""] + t5
    (HERE / "comparison_tables.tex").write_text("\n".join(L) + "\n")
    print("rows with split means of different sign:", len(DAGGER))


if __name__ == "__main__":
    main()
