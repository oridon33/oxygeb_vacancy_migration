#!/usr/bin/env python3
import argparse
import csv
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

CONV_STR = "reached required accuracy"
OUT_TEST_CONV_STR = "reached required accuracy - stopping structural energy minimisation"


def run(cmd, cwd=None, check=True):
    p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p


def read_poscar(path):
    lines = path.read_text().splitlines()
    scale = float(lines[1].split()[0])
    lattice = np.array([list(map(float, lines[i].split())) for i in range(2, 5)]) * scale

    species = lines[5].split()
    counts = list(map(int, lines[6].split()))

    idx = 7
    selective = False
    if lines[idx].strip().lower().startswith("s"):
        selective = True
        idx += 1

    mode = lines[idx].strip().lower()
    idx += 1
    n_atoms = sum(counts)

    coords = np.array([list(map(float, lines[idx + i].split()[:3])) for i in range(n_atoms)])
    if mode.startswith("c"):
        coords = coords @ np.linalg.inv(lattice)

    header = lines[:idx]
    return header, species, counts, coords, lattice, selective


def write_poscar(path, header, frac_coords):
    out = header[:]
    for c in frac_coords:
        w = np.mod(c, 1.0)
        out.append(f"  {w[0]:.16f}  {w[1]:.16f}  {w[2]:.16f}")
    path.write_text("\n".join(out) + "\n")


def atom_blocks(counts):
    blocks = []
    s = 0
    for c in counts:
        blocks.append((s, s + c))
        s += c
    return blocks


def pbc_cost(a, b, lattice):
    n = len(a)
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            d = b[j] - a[i]
            d -= np.round(d)
            m[i, j] = np.linalg.norm(d @ lattice)
    return m


def fix_overlaps(poscar_path, threshold=1.0, max_iter=12):
    header, species, counts, fcoords, lattice, _ = read_poscar(poscar_path)
    inv = np.linalg.inv(lattice)

    changed = False
    n = len(fcoords)
    for _ in range(max_iter):
        overlaps = []
        for i in range(n):
            for j in range(i + 1, n):
                d = fcoords[i] - fcoords[j]
                d -= np.round(d)
                cd = d @ lattice
                dist = np.linalg.norm(cd)
                if dist < threshold:
                    overlaps.append((i, j, cd, dist))
        if not overlaps:
            if changed:
                write_poscar(poscar_path, header, fcoords)
            return False

        changed = True
        for i, j, cd, dist in overlaps:
            if dist < 1e-8:
                cd = np.random.rand(3) - 0.5
                dist = np.linalg.norm(cd)
            direction = cd / dist
            push = (threshold - dist) / 2.0 + 0.05
            ci = fcoords[i] @ lattice + direction * push
            cj = fcoords[j] @ lattice - direction * push
            fcoords[i] = ci @ inv
            fcoords[j] = cj @ inv

    write_poscar(poscar_path, header, fcoords)
    return True


def generate_hopping_csv(poscar, out_csv, neighbors=6):
    header, species, counts, frac, lattice, _ = read_poscar(poscar)
    if "O" not in species:
        raise RuntimeError("POSCAR has no oxygen species 'O'.")

    o_idx = species.index("O")
    start = sum(counts[:o_idx])
    n_o = counts[o_idx]
    of = frac[start:start + n_o]
    oc = of @ lattice
    inv = np.linalg.inv(lattice)

    rows = []
    hop_id = 1
    for i in range(n_o):
        cand = []
        for j in range(n_o):
            if i == j:
                continue
            df = (oc[j] - oc[i]) @ inv
            df -= np.round(df)
            dr = df @ lattice
            d = np.linalg.norm(dr)
            cand.append((d, j, dr))
        cand.sort(key=lambda x: x[0])
        for rank, (d, j, dr) in enumerate(cand[:neighbors], start=1):
            rows.append([
                hop_id, i + 1, j + 1, rank,
                f"{of[i,0]:.8f}", f"{of[i,1]:.8f}", f"{of[i,2]:.8f}",
                f"{of[j,0]:.8f}", f"{of[j,1]:.8f}", f"{of[j,2]:.8f}",
                f"{d:.8f}", f"{dr[0]:.8f}", f"{dr[1]:.8f}", f"{dr[2]:.8f}",
            ])
            hop_id += 1

    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "hop_id","initial_O_index","final_O_index","neighbor_rank",
            "initial_frac_x","initial_frac_y","initial_frac_z",
            "final_frac_x","final_frac_y","final_frac_z",
            "hop_distance_A","hop_vec_x_A","hop_vec_y_A","hop_vec_z_A"
        ])
        w.writerows(rows)
    return len(rows)


def build_hops(csv_path, defect_dir, out_root):
    rows = list(csv.DictReader(csv_path.open()))
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for r in rows:
        hop = int(r["hop_id"])
        i = int(r["initial_O_index"])
        j = int(r["final_O_index"])
        low, high = min(i, j), max(i, j)

        s1 = defect_dir / f"atom{low}" / "relax"
        s2 = defect_dir / f"atom{high}" / "relax"
        files = [s1 / "CONTCAR", s1 / "OUTCAR", s2 / "CONTCAR", s2 / "OUTCAR"]
        for fp in files:
            if not fp.exists():
                raise FileNotFoundError(fp)

        d = out_root / f"hop_{hop:03d}"
        d.mkdir()
        shutil.copy2(files[0], d / "POSCAR1")
        shutil.copy2(files[1], d / "OUTCAR1")
        shutil.copy2(files[2], d / "POSCAR2")
        shutil.copy2(files[3], d / "OUTCAR2")
    return len(rows)


def copy_common_files(base_dir, hop_root):
    names = ["INCAR", "KPOINTS", "POTCAR", "vasp_cpu", "nebmake.pl", "nebresults.pl"]
    for n in names:
        if not (base_dir / n).exists():
            raise FileNotFoundError(base_dir / n)

    hops = sorted([d for d in hop_root.glob("hop_*") if d.is_dir()])
    for h in hops:
        for n in names:
            shutil.copy2(base_dir / n, h / n)
    return len(hops)


def setup_neb_images(hop_root, num_images=3, overlap_threshold=1.0):
    final_name = f"{num_images+1:02d}"
    bad = []
    hops = sorted([d for d in hop_root.glob("hop_*") if d.is_dir()])

    for h in hops:
        f00 = h / "00"
        ff = h / final_name
        f00.mkdir(exist_ok=True)
        ff.mkdir(exist_ok=True)

        p00 = f00 / "POSCAR"
        pf = ff / "POSCAR"
        shutil.copy2(h / "POSCAR1", p00)
        shutil.copy2(h / "POSCAR2", pf)
        if (h / "OUTCAR1").exists():
            shutil.copy2(h / "OUTCAR1", f00 / "OUTCAR")
        if (h / "OUTCAR2").exists():
            shutil.copy2(h / "OUTCAR2", ff / "OUTCAR")

        h0, sp0, c0, x0, lat0, _ = read_poscar(p00)
        _, spf, cf, xf, latf, _ = read_poscar(pf)
        if sp0 != spf or c0 != cf:
            raise RuntimeError(f"Species/count mismatch in {h}")

        xs = np.zeros_like(xf)
        for s, e in atom_blocks(c0):
            cost = pbc_cost(x0[s:e], xf[s:e], lat0)
            ri, cj = linear_sum_assignment(cost)
            xs[s:e] = xf[s:e][cj]
        write_poscar(pf, h0, xs)

        dx = xs - x0
        dx -= np.round(dx)
        for i in range(1, num_images + 1):
            frac = i / (num_images + 1)
            xi = x0 + frac * dx
            di = h / f"{i:02d}"
            di.mkdir(exist_ok=True)
            write_poscar(di / "POSCAR", h0, xi)

        remain = False
        for i in range(num_images + 2):
            if fix_overlaps(h / f"{i:02d}" / "POSCAR", threshold=overlap_threshold):
                remain = True
        if remain:
            bad.append(h.name)

    return hops, bad


def submit_hops(hops):
    job_map = {}
    for h in hops:
        p = run(["sbatch", "vasp_cpu"], cwd=h)
        m = re.search(r"Submitted batch job\s+(\d+)", p.stdout)
        if not m:
            raise RuntimeError(f"Could not parse sbatch output for {h}: {p.stdout}")
        job_map[h] = int(m.group(1))
    return job_map


def is_job_active(job_id):
    p = subprocess.run(["squeue", "-j", str(job_id), "-h"], text=True, capture_output=True)
    return bool(p.stdout.strip())


def slurm_elapsed_to_sec(elapsed):
    elapsed = elapsed.strip()
    if not elapsed:
        return 0
    days = 0
    if "-" in elapsed:
        d, rest = elapsed.split("-", 1)
        days = int(d)
    else:
        rest = elapsed

    parts = rest.split(":")
    if len(parts) == 3:
        hh, mm, ss = map(int, parts)
    elif len(parts) == 2:
        hh = 0
        mm, ss = map(int, parts)
    else:
        return 0
    return days * 86400 + hh * 3600 + mm * 60 + ss


def hop_converged(hop_dir, num_images=3):
    out_test = hop_dir / "out.test"
    if out_test.exists():
        txt = out_test.read_text(errors="ignore")
        if OUT_TEST_CONV_STR in txt:
            return True

    for i in range(num_images + 2):
        outcar = hop_dir / f"{i:02d}" / "OUTCAR"
        if not outcar.exists():
            return False
        txt = outcar.read_text(errors="ignore")
        if CONV_STR not in txt:
            return False
    return True


def prepare_restart_inputs(hop_dir, num_images=3):
    """
    For each image folder, rotate POSCAR -> POSCAR1 and CONTCAR -> POSCAR
    when CONTCAR exists, to restart from the latest relaxed geometry.
    """
    for i in range(num_images + 2):
        img = hop_dir / f"{i:02d}"
        poscar = img / "POSCAR"
        poscar1 = img / "POSCAR1"
        contcar = img / "CONTCAR"
        if not contcar.exists():
            continue

        if poscar1.exists():
            poscar1.unlink()
        if poscar.exists():
            poscar.rename(poscar1)
        contcar.rename(poscar)


def is_stalled_job(hop_dir, elapsed_sec, stalled_sec=3600, out_file="out.test"):
    if elapsed_sec < stalled_sec:
        return False

    # Prefer image-level activity checks over out.test because some Slurm/VASP
    # launch setups keep out.test empty while computation proceeds in 01/02/03.
    newest_mtime = 0.0
    for i in range(1, 4):  # active NEB images for num_images=3
        img = hop_dir / f"{i:02d}"
        for name in ("OUTCAR", "OSZICAR", "vasprun.xml"):
            p = img / name
            if p.exists():
                newest_mtime = max(newest_mtime, p.stat().st_mtime)

    if newest_mtime > 0.0:
        inactive_for = time.time() - newest_mtime
        return inactive_for >= stalled_sec

    # Fallback when image files are missing: keep legacy out.test behavior.
    out_path = hop_dir / out_file
    if not out_path.exists():
        return True
    return out_path.stat().st_size == 0


def suggested_vasp_resources():
    return {
        "nodes": "3",
        "tasks-per-node": "48",
        "cpus-per-task": "1",
        "mem": "200G",
        "time": "72:00:00",
    }


def print_vasp_resource_suggestion():
    prof = suggested_vasp_resources()
    print("Suggested vasp_cpu resources for stability:")
    print(f"  #SBATCH --nodes={prof['nodes']}")
    print(f"  #SBATCH --tasks-per-node={prof['tasks-per-node']}")
    print(f"  #SBATCH --cpus-per-task={prof['cpus-per-task']}")
    print(f"  #SBATCH --mem={prof['mem']}")
    print(f"  #SBATCH --time={prof['time']}")


def maybe_update_vasp_cpu(hop_dir, ask_update=True):
    vasp_cpu = hop_dir / "vasp_cpu"
    if not vasp_cpu.exists():
        return False
    if not ask_update:
        return False

    ans = input("Do you want to update hop vasp_cpu with suggested resources before resubmit? (yes/no): ").strip().lower()
    if ans not in {"yes", "y"}:
        return False

    prof = suggested_vasp_resources()
    txt = vasp_cpu.read_text()

    def set_or_add(text, key, value):
        pat = rf"(?m)^#SBATCH\s+--{re.escape(key)}=.*$"
        repl = f"#SBATCH --{key}={value}"
        if re.search(pat, text):
            return re.sub(pat, repl, text)
        return text + ("\n" if not text.endswith("\n") else "") + repl + "\n"

    txt = set_or_add(txt, "nodes", prof["nodes"])
    txt = set_or_add(txt, "tasks-per-node", prof["tasks-per-node"])
    txt = set_or_add(txt, "cpus-per-task", prof["cpus-per-task"])
    txt = set_or_add(txt, "mem", prof["mem"])
    txt = set_or_add(txt, "time", prof["time"])
    vasp_cpu.write_text(txt)
    return True


def _parse_slurm_time_to_sec(val):
    s = val.strip()
    if "-" in s:
        d, rest = s.split("-", 1)
        days = int(d)
    else:
        days, rest = 0, s
    parts = rest.split(":")
    if len(parts) == 3:
        h, m, sec = map(int, parts)
    elif len(parts) == 2:
        h, m = map(int, parts)
        sec = 0
    else:
        h, m, sec = int(parts[0]), 0, 0
    return days * 86400 + h * 3600 + m * 60 + sec


def _format_sec_as_slurm_time(sec):
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def slurm_time_limited(hop_dir):
    logs = sorted(hop_dir.glob("slurm-*.out"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not logs:
        return False
    txt = logs[0].read_text(errors="ignore")
    return "DUE TO TIME LIMIT" in txt


def _latest_slurm_log(hop_dir):
    logs = sorted(hop_dir.glob("slurm-*.out"), key=lambda p: p.stat().st_mtime, reverse=True)
    return logs[0] if logs else None


def _read_tail(path, max_chars=200000):
    if not path or not path.exists():
        return ""
    txt = path.read_text(errors="ignore")
    if len(txt) <= max_chars:
        return txt
    return txt[-max_chars:]


def classify_failure(hop_dir, num_images=3):
    patterns = [
        ("walltime", [r"DUE TO TIME LIMIT"]),
        ("zbrent", [r"\bZBRENT\b"]),
        ("edddav", [r"\bEDDDAV\b"]),
        ("rmm", [r"RMM:\s*.*ZHEGV", r"WARNING:\s*Sub-Space-Matrix"]),
        ("missing_restart", [r"very serious problems", r"internal error in subroutine"]),
    ]
    haystacks = []
    slurm_log = _latest_slurm_log(hop_dir)
    haystacks.append(_read_tail(slurm_log))
    out_test = hop_dir / "out.test"
    haystacks.append(_read_tail(out_test))
    for i in range(1, num_images + 1):
        outcar = hop_dir / f"{i:02d}" / "OUTCAR"
        haystacks.append(_read_tail(outcar))
    txt = "\n".join(haystacks)
    for label, pats in patterns:
        for pat in pats:
            if re.search(pat, txt, flags=re.IGNORECASE):
                return label
    return "unknown"


def update_incar_for_failure(hop_dir, failure_label):
    incar = hop_dir / "INCAR"
    if not incar.exists():
        return False
    txt = incar.read_text()
    original = txt

    def set_or_add(text, key, value):
        pat = rf"(?mi)^\s*{re.escape(key)}\s*=.*$"
        repl = f"{key} = {value}"
        if re.search(pat, text):
            return re.sub(pat, repl, text)
        return text + ("\n" if not text.endswith("\n") else "") + repl + "\n"

    if failure_label in {"edddav", "rmm"}:
        txt = set_or_add(txt, "ALGO", "Normal")
        txt = set_or_add(txt, "NELM", "180")
        txt = set_or_add(txt, "AMIX", "0.10")
        txt = set_or_add(txt, "BMIX", "0.0001")
    elif failure_label == "zbrent":
        txt = set_or_add(txt, "POTIM", "0.10")
        txt = set_or_add(txt, "NSW", "400")
    elif failure_label == "missing_restart":
        txt = set_or_add(txt, "ISTART", "0")
        txt = set_or_add(txt, "ICHARG", "2")

    if txt != original:
        incar.write_text(txt)
        return True
    return False


def clean_restart_files(hop_dir, num_images=3):
    removed = 0
    for i in range(num_images + 2):
        img = hop_dir / f"{i:02d}"
        for name in ("WAVECAR", "CHGCAR"):
            p = img / name
            if p.exists():
                p.unlink()
                removed += 1
    return removed


def load_recovery_state(hop_dir):
    p = hop_dir / ".neb_agent_state.json"
    if not p.exists():
        return {"attempt": 0, "last_error": "", "last_action": ""}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {"attempt": 0, "last_error": "", "last_action": ""}


def save_recovery_state(hop_dir, state):
    p = hop_dir / ".neb_agent_state.json"
    p.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")


def apply_recovery_actions(hop_dir, failure_label, num_images=3):
    actions = []
    if failure_label in {"missing_restart"}:
        removed = clean_restart_files(hop_dir, num_images=num_images)
        if removed:
            actions.append(f"removed_restart_files={removed}")
    if failure_label in {"edddav", "rmm", "zbrent", "missing_restart"}:
        if update_incar_for_failure(hop_dir, failure_label):
            actions.append("updated_INCAR")
    if failure_label == "walltime":
        updated, old_t, new_t = auto_fix_time_limit(hop_dir)
        if updated:
            actions.append(f"time_limit:{old_t or 'missing'}->{new_t}")
    return actions


def auto_fix_time_limit(hop_dir, min_time="72:00:00", step_hours=24, max_time="72:00:00"):
    vasp_cpu = hop_dir / "vasp_cpu"
    if not vasp_cpu.exists():
        return False, None, None
    txt = vasp_cpu.read_text()
    m = re.search(r"(?m)^#SBATCH\s+--time=(.+)$", txt)
    old = m.group(1).strip() if m else None
    min_sec = _parse_slurm_time_to_sec(min_time)
    max_sec = _parse_slurm_time_to_sec(max_time)
    step_sec = int(step_hours) * 3600
    if old is None:
        new_sec = min_sec
        txt = txt + ("\n" if not txt.endswith("\n") else "") + f"#SBATCH --time={_format_sec_as_slurm_time(new_sec)}\n"
    else:
        old_sec = _parse_slurm_time_to_sec(old)
        new_sec = old_sec
        if old_sec < min_sec:
            new_sec = min_sec
        elif slurm_time_limited(hop_dir):
            new_sec = min(old_sec + step_sec, max_sec)
        if new_sec == old_sec:
            return False, old, old
        txt = re.sub(r"(?m)^#SBATCH\s+--time=.*$", f"#SBATCH --time={_format_sec_as_slurm_time(new_sec)}", txt)
    vasp_cpu.write_text(txt)
    new = _format_sec_as_slurm_time(new_sec)
    return True, old, new


def monitor_and_resubmit(
    hops,
    job_map,
    check_sec=120,
    max_resubmit=5,
    num_images=3,
    stalled_sec=1500,
    out_file="out.test",
    status_log_file=None,
    status_log_interval=3600,
    dry_run_recovery=False,
):
    resub = {h: 0 for h in hops}
    done = set()
    last_status_log = 0.0

    def maybe_log_status(force=False):
        nonlocal last_status_log
        if not status_log_file:
            return
        now = time.time()
        if not force and (now - last_status_log) < status_log_interval:
            return
        active = active_job_info_for_hops(hops)
        converged_now = [h for h in hops if hop_converged(h, num_images=num_images)]
        pending_now = [h for h in hops if h not in converged_now and h not in active]
        line = (
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"total={len(hops)} converged={len(converged_now)} "
            f"active={len(active)} pending={len(pending_now)}"
        )
        with open(status_log_file, "a") as f:
            f.write(line + "\n")
        last_status_log = now

    while len(done) < len(hops):
        maybe_log_status()
        live = active_job_info_for_hops(hops)
        for h in hops:
            if h in done:
                continue

            if hop_converged(h, num_images=num_images):
                done.add(h)
                continue

            info = live.get(h)
            if info is not None:
                jid = info["job_id"]
                if is_stalled_job(h, info["elapsed_sec"], stalled_sec=stalled_sec, out_file=out_file):
                    print(
                        f"Unhealthy job detected for {h.name} (job {jid}) after {info['elapsed_sec']}s "
                        f"with empty/missing {out_file}. This job will fail."
                    )
                    if dry_run_recovery:
                        failure = classify_failure(h, num_images=num_images)
                        planned = apply_recovery_actions(h, failure, num_images=num_images)
                        print(
                            f"[DRY-RUN] {h.name}: would cancel job {jid}; "
                            f"error={failure}; actions={','.join(planned) if planned else 'restart_only'}"
                        )
                        continue
                    updated, old_t, new_t = auto_fix_time_limit(h)
                    if updated:
                        print(f"Adjusted {h.name} time limit: {old_t or 'missing'} -> {new_t}")
                    run(["scancel", str(jid)], check=False)
                    job_map.pop(h, None)
                else:
                    continue

            if max_resubmit > 0 and resub[h] >= max_resubmit:
                continue

            failure = classify_failure(h, num_images=num_images)
            state = load_recovery_state(h)
            state["attempt"] = int(state.get("attempt", 0)) + 1
            state["last_error"] = failure

            actions = apply_recovery_actions(h, failure, num_images=num_images)
            if failure == "unknown":
                updated, old_t, new_t = auto_fix_time_limit(h)
                if updated:
                    actions.append(f"time_limit:{old_t or 'missing'}->{new_t}")
            state["last_action"] = ",".join(actions) if actions else "restart_only"

            if dry_run_recovery:
                print(
                    f"[DRY-RUN] {h.name}: would resubmit; "
                    f"attempt={state['attempt']}; error={failure}; action={state['last_action']}"
                )
                continue

            save_recovery_state(h, state)

            prepare_restart_inputs(h, num_images=num_images)
            p = run(["sbatch", "vasp_cpu"], cwd=h, check=False)
            if p.returncode != 0:
                # Keep monitoring loop alive; retry in next cycle after auto-fixes.
                err = (p.stderr or "").strip().splitlines()
                last = err[-1] if err else "unknown sbatch error"
                print(f"Resubmit failed for {h.name}: {last}")
                continue
            m = re.search(r"Submitted batch job\s+(\d+)", p.stdout)
            if m:
                job_map[h] = int(m.group(1))
                resub[h] += 1
                print(
                    f"Resubmitted {h.name} as job {job_map[h]} "
                    f"(attempt={state['attempt']}, error={failure}, action={state['last_action']})"
                )

        if max_resubmit > 0:
            pending = [h for h in hops if h not in done and resub[h] < max_resubmit]
        else:
            pending = [h for h in hops if h not in done]
        if not pending:
            break
        print(
            f"Completed {len(done)}/{len(hops)} hops. "
            f"Pending/resubmittable: {len(pending)}. Waiting {check_sec}s..."
        )
        time.sleep(check_sec)

    failed = [h.name for h in hops if h not in done]
    maybe_log_status(force=True)
    return len(done), failed


def discover_hops(hop_root):
    return sorted([d for d in hop_root.glob("hop_*") if d.is_dir()])


def summarize_completion(hops, num_images=3):
    completed = [h for h in hops if hop_converged(h, num_images=num_images)]
    return len(completed), completed


def active_job_info_for_hops(hops):
    p = subprocess.run(
        ["squeue", "-h", "-u", getpass.getuser(), "-o", "%A|%Z|%M|%t"],
        text=True,
        capture_output=True,
    )
    if p.returncode != 0:
        return {}

    by_path = {}
    hop_paths = {str(h.resolve()): h for h in hops}
    for line in p.stdout.splitlines():
        parts = line.strip().split("|", 3)
        if len(parts) != 4:
            continue
        jid, workdir, elapsed, state = [x.strip() for x in parts]
        if not jid.isdigit():
            continue
        h = hop_paths.get(workdir)
        if h is not None:
            by_path[h] = {
                "job_id": int(jid),
                "elapsed_sec": slurm_elapsed_to_sec(elapsed),
                "state": state,
            }
    return by_path


def ask_defect_dir(default=None):
    prompt = "Enter defect folder path (contains atom1..atomN/relax): "
    if default:
        prompt = f"Enter defect folder path [{default}]: "
    ans = input(prompt).strip()
    if not ans and default:
        ans = default
    p = Path(ans).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def main():
    parser = argparse.ArgumentParser(description="NEB agent for oxygen-vacancy migration in rocksalt structures")
    parser.add_argument("--base-dir", default="/scratch/oopetub/HEO/diffusion/3.MgZnO/NEB2")
    parser.add_argument("--poscar", default=None)
    parser.add_argument("--defect-dir", default=None)
    parser.add_argument("--hop-root", default=None)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--neighbors", type=int, default=6)
    parser.add_argument("--num-images", type=int, default=3)
    parser.add_argument("--overlap-threshold", type=float, default=1.0)
    parser.add_argument("--check-sec", type=int, default=120)
    parser.add_argument("--max-resubmit", type=int, default=0)
    parser.add_argument("--no-submit", action="store_true")
    parser.add_argument("--monitor-only", action="store_true")
    parser.add_argument("--status-once", action="store_true")
    parser.add_argument("--stalled-sec", type=int, default=1500)
    parser.add_argument("--out-file", default="out.test")
    parser.add_argument("--status-log-file", default=None)
    parser.add_argument("--status-log-interval", type=int, default=3600)
    parser.add_argument("--dry-run-recovery", action="store_true")
    parser.add_argument("--auto-approve-recovery", action="store_true")
    args = parser.parse_args()

    base = Path(args.base_dir).resolve()
    poscar = Path(args.poscar).resolve() if args.poscar else (base / "POSCAR")
    csv_path = Path(args.csv).resolve() if args.csv else (base / "oxygen_migration_hopping.csv")
    hop_root = Path(args.hop_root).resolve() if args.hop_root else (base / "hop_pairs_192")

    if not poscar.exists() and not args.monitor_only:
        raise FileNotFoundError(poscar)

    if args.status_once:
        if not hop_root.exists():
            raise FileNotFoundError(hop_root)
        hops = discover_hops(hop_root)
        if not hops:
            raise RuntimeError(f"No hop_* folders found in {hop_root}")
        done_now, _ = summarize_completion(hops, num_images=args.num_images)
        print(f"Status: completed hops {done_now}/{len(hops)}")
        return

    if args.monitor_only:
        if not hop_root.exists():
            raise FileNotFoundError(hop_root)
        hops = discover_hops(hop_root)
        if not hops:
            raise RuntimeError(f"No hop_* folders found in {hop_root}")

        done_now, _ = summarize_completion(hops, num_images=args.num_images)
        print(f"Monitor-only: completed hops now {done_now}/{len(hops)}")

        print("Checking for active jobs and monitoring/resubmitting incomplete hops")
        if not args.dry_run_recovery and args.max_resubmit != 0 and not args.auto_approve_recovery:
            ans = input("Monitor mode may cancel/resubmit jobs. Continue? (yes/no): ").strip().lower()
            if ans not in {"yes", "y"}:
                print("Recovery monitor cancelled by user.")
                return
        info_map = active_job_info_for_hops(hops)
        job_map = {h: info["job_id"] for h, info in info_map.items()}

        converged, failed = monitor_and_resubmit(
            hops,
            job_map,
            check_sec=args.check_sec,
            max_resubmit=args.max_resubmit,
            num_images=args.num_images,
            stalled_sec=args.stalled_sec,
            out_file=args.out_file,
            status_log_file=args.status_log_file,
            status_log_interval=args.status_log_interval,
            dry_run_recovery=args.dry_run_recovery,
        )

        print("\n=== Final Report ===")
        print(f"Completed hops: {converged}/{len(hops)}")
        if failed:
            print("Not converged within retry limit:")
            for f in failed:
                print(f"  - {f}")
        return

    defect_default = args.defect_dir
    defect = Path(defect_default).resolve() if defect_default else ask_defect_dir()

    print("Step 1: Generate oxygen hopping CSV")
    n_hops = generate_hopping_csv(poscar, csv_path, neighbors=args.neighbors)
    print(f"  CSV: {csv_path} ({n_hops} hops)")

    print("Step 2: Build hop folders from defect atom relax outputs")
    n = build_hops(csv_path, defect, hop_root)
    print(f"  Hop folders: {hop_root} ({n})")

    print("Step 3: Copy common NEB files")
    copy_common_files(base, hop_root)

    print("Step 4: Setup NEB images + overlap fix")
    hops, bad = setup_neb_images(hop_root, num_images=args.num_images, overlap_threshold=args.overlap_threshold)
    if bad:
        print(f"  Warning: {len(bad)} hops still flagged with overlap warnings")

    if args.no_submit:
        print("Step 5 skipped: --no-submit used")
        return

    choice = input("Submit all hops now with 'sbatch vasp_cpu'? (yes/no): ").strip().lower()
    if choice not in {"yes", "y"}:
        print("Submission skipped.")
        return

    print("Step 5: Submit jobs")
    job_map = submit_hops(hops)
    print(f"  Submitted {len(job_map)} jobs")

    print("Step 6: Monitor and auto-resubmit until minimum relaxation is reached")
    if not args.dry_run_recovery and args.max_resubmit != 0 and not args.auto_approve_recovery:
        ans = input("Step 6 may cancel/resubmit jobs. Continue? (yes/no): ").strip().lower()
        if ans not in {"yes", "y"}:
            print("Monitoring/resubmission cancelled by user.")
            return
    converged, failed = monitor_and_resubmit(
        hops,
        job_map,
        check_sec=args.check_sec,
        max_resubmit=args.max_resubmit,
        num_images=args.num_images,
        stalled_sec=args.stalled_sec,
        out_file=args.out_file,
        status_log_file=args.status_log_file,
        status_log_interval=args.status_log_interval,
        dry_run_recovery=args.dry_run_recovery,
    )

    print("\n=== Final Report ===")
    print(f"Completed hops: {converged}/{len(hops)}")
    if failed:
        print("Not converged within retry limit:")
        for f in failed:
            print(f"  - {f}")


if __name__ == "__main__":
    main()
