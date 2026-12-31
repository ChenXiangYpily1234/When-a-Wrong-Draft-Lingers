import collections
import json
import re


def state(x):
    sol = x["solution"].strip()
    a = re.sub(r"[\s$]", "", x["truth"])
    # Preserve contiguous official steps; skip leading summaries.
    starts = [0] + [
        m.end() for m in re.finditer(r"(?<=[.!?])\s+|\n\n+", sol[: min(len(sol) // 3, 400)])
    ]
    for start in starts:
        if start and not re.search(
            r"answer|maximum|minimum|namely|only|possible|moves|solutions?|required|clearly|result|claim|show|asy|figure|diagram|correct|prove|is |equal",
            sol[:start],
            re.I,
        ):
            continue
        ends = []
        for m in re.finditer(r"(?<=[.!?;])\s+|\n+|\\\]|\$\s+(?=[A-Z])", sol[start:]):
            t = sol[start : start + m.end()].strip()
            if len(t) > 550 or start + len(t) > 0.8 * len(sol):
                break
            if (
                len(t) < 20
                or t.count("$") % 2
                or t.count("{") != t.count("}")
                or t.count("\\[") != t.count("\\]")
            ):
                continue
            if re.search(
                r"\\boxed|\\fbox|answer|(?:largest|smallest) possible|we (?:will )?(?:show|prove) that|editor.s note|is the (?:minimum|maximum)|maximum is|minimum is|only solution|namely|[Aa]sy\]|diagram|figure|image|<img|therefore the|hence the|we claim|^the required|[=,+\-]$",
                t,
                re.I,
            ):
                continue
            if a and len(a) > 2 and a in re.sub(r"[\s$]", "", t):
                continue
            if (
                a
                and len(a) <= 2
                and re.search(r"(?:=| is | are | in )\s*\$?" + re.escape(a) + r"\$?[. ]*$", t)
            ):
                continue
            if not re.search(r"[$=\\0-9]", t):
                continue
            if re.search(
                r"\b(and|or|so|thus|since|then|because|that|hence|with|where|which|for|if|the|to|by|from|we|of|is|are|be|a)$",
                t,
                re.I,
            ) or t.count("\\begin{") != t.count("\\end{"):
                continue
            if (
                a
                and len(a) <= 2
                and re.search(
                    r"\b(?:is|are|equals|obtain|find|gives|yields|have|only|namely)\s*\$?"
                    + re.escape(a)
                    + r"\$?(?:\s*[.]|$)",
                    t,
                    re.I,
                )
            ):
                continue
            ends.append(t)
        if ends:
            return min(ends, key=lambda t: abs(len(t) - min(250, len(sol) * 0.35)))
    # Isolate first completed identity from a chained derivation.
    for expr in re.findall(
        r"\$([^$]+)\$|\\\[(.*?)\\\]|\\begin\{align\*?\}(.*?)\\end\{align\*?\}", sol, re.S
    ):
        v = next((z for z in expr if z), "").replace("&", "").split("\\\\")[0].strip()
        if "=" not in v or sol.find(next(z for z in expr if z)) > len(sol) * 0.55:
            continue
        v = "=".join(v.split("=")[:2]).strip().rstrip(".,;")
        if (
            len(v) < 7
            or len(v) > 300
            or re.search(r"boxed|fbox|\\begin|\\end|[=+<>-]$", v)
            or v.count("{") != v.count("}")
            or v.count("(") != v.count(")")
        ):
            continue
        rhs = re.sub(r"\s+", "", v.split("=")[1])
        if (
            not rhs
            or rhs == a
            or (len(a) > 2 and a in rhs)
            or v.count("\\left") != v.count("\\right")
        ):
            continue
        return "$" + v + "$"
    return ""


if __name__ == "__main__":
    p = json.load(open("pool.json"))
    ok = [x for x in p if state(x)]
    print(len(ok), collections.Counter(x["id"].split("/")[0] for x in ok))
    for i in [x for x in p if not state(x)][:5]:
        print(i["solution"][:110])
