"""Post-hoc sensitivity of the observed error benefit to omitting one speaker."""
from plan import require
from evidence import distance
from collections import defaultdict


def observations(rows):
    for row in rows:
        def cost(k):
            return distance(row["reference"], row["streams"][row["route"][k]]["words"])
        yield row["uid"], len(row["reference"]), cost("dnnl"), cost("repair")


def report(rows):
    by_speaker = defaultdict(list)
    for uid, size, d, p in observations(rows):
        by_speaker[uid.split("-")[0]].append((size, d, p))
    require(len(by_speaker) == 40 and all(len(g) == 4 for g in by_speaker.values()),
            "wrong speaker groups")
    changes = [sum(d-p for _, d, p in values) for values in by_speaker.values()]
    leave = [sum(changes)-n for n in changes]
    others = [x for key, values in by_speaker.items() if key != "4970" for x in values]
    words, signed, repaired = map(sum, zip(*others, strict=True))
    return dict(fewer=sum(k > 0 for k in changes), more=sum(k < 0 for k in changes),
                equal=changes.count(0), leave_one_min=min(leave), leave_one_max=max(leave),
                without_4970=dict(words=words, dnnl=signed, repair=repaired))


def numbers(s):
    return int.from_bytes(s.encode("ascii"), "big")


def source(rows, metrics):
    """Bind short integer rows to the same IDs and optimal word costs as the main certificate."""
    rows = list(observations(rows))
    groups = sorted({uid.split("-")[0] for uid, *_ in rows})
    tags = ",".join(str(numbers(g)) for g in groups)
    concrete = ",\n".join(f"({numbers(uid.split('-')[0])}, {numbers(uid)}, {words}, {d}, {p})" for uid, words, d, p in rows)
    low, high = metrics["leave_one_min"], metrics["leave_one_max"]
    rest = metrics["without_4970"]
    return f"""
-- Post-hoc sensitivity analysis. 45 is the ASCII hyphen.
def prefixField : Nat → Nat → Nat
  | 0, _ => 0
  | k+1, x => if x%256 = 45 then x/256 else prefixField k (x/256)

def speaker (id : Nat) := prefixField 24 (prefixField 24 id)
def tags : List Nat := [{tags}]
abbrev Row := Nat × Nat × Nat × Nat × Nat
def rows : List Row := [{concrete}]

def computed : List Row := (actual.zip paired).map fun (id, d, p) =>
  (speaker id, id, d.reference.length, errors d.reference d.output, errors p.reference p.output)

def membership := rows.map Prod.fst
def byTag (id : Nat) := rows.filter fun x => x.1 == id
def exceptTag (id : Nat) := rows.filter fun x => x.1 != id
def gain (xs : List Row) : Int := (xs.map fun (_,_,_,d,p) => (d : Int) - p).sum
def gains := tags.map fun t => gain (byTag t)
def omissions := tags.map fun t => gain (exceptTag t)
def remaining := exceptTag {numbers('4970')}

theorem speakerSensitivity : computed = rows ∧ tags.Nodup ∧ tags.length = 40 ∧
    membership.all (fun i => decide (i ∈ tags)) = true ∧
    tags.all (fun t => decide ((byTag t).length = 4)) = true ∧
    gains.countP (fun n => decide (0 < n)) = {metrics['fewer']} ∧
    gains.countP (fun n => decide (n < 0)) = {metrics['more']} ∧ gains.count 0 = {metrics['equal']} ∧
    ({low} : Int) ∈ omissions ∧ ({high} : Int) ∈ omissions ∧
    omissions.all (fun n => decide ({low} ≤ n ∧ n ≤ {high})) = true ∧
    (remaining.map fun (_,_,n,_,_) => n).sum = {rest['words']} ∧
    (remaining.map fun (_,_,_,d,_) => d).sum = {rest['dnnl']} ∧
    (remaining.map fun (_,_,_,_,p) => p).sum = {rest['repair']} ∧
    ({numbers('4970')}, {numbers('4970-29093-0005')}, 63, 12, 6) ∈ rows := by decide +kernel
"""
