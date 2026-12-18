from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import numpy as np

AA3_TO_1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "MSE": "M",  # Selenomethionine is standard in crystallographic models
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "U",
    "PYL": "O",
}


@dataclass(frozen=True)
class StructureResidue:
    resname: str
    aa: str
    resseq: int | None
    icode: str
    ca_coord: tuple[float, float, float]


@dataclass(frozen=True)
class ChainAlignment:
    residues: list[StructureResidue]
    coords: np.ndarray
    sequence_positions: list[int]  # 1-based positions in full target sequence
    sequence_length: int
    aligned_residues: int
    missing_residues: int
    n_trim: int
    c_trim: int
    internal_gaps: int
    alignment_mode: str

    @property
    def sequence_coverage(self) -> float:
        return float(self.aligned_residues) / float(max(self.sequence_length, 1))

    @property
    def is_strictly_complete(self) -> bool:
        return (
            self.sequence_length > 0
            and self.aligned_residues == self.sequence_length
            and self.missing_residues == 0
            and self.n_trim == 0
            and self.c_trim == 0
            and self.internal_gaps == 0
        )


@dataclass(frozen=True)
class SelectedStructure:
    structure_path: Path
    structure_source: Literal["experimental", "predicted"]
    selection_reason: str
    coords: np.ndarray
    sequence_positions: list[int]
    sequence_length: int
    aligned_residues: int
    missing_residues: int
    internal_gaps: int
    alignment_mode: str
    experimental_checked_path: str | None = None
    experimental_missing_residues: int | None = None
    experimental_internal_gaps: int | None = None


def normalize_sequence(sequence: str) -> str:
    seq = "".join(ch for ch in str(sequence or "").strip().upper() if "A" <= ch <= "Z")
    return seq


def _aa3_to_1(resname: str) -> str:
    return AA3_TO_1.get(str(resname or "").strip().upper(), "X")


def _parse_int(value: str | None) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text in {".", "?"}:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _tokenize_mmcif_line(line: str) -> list[str]:
    tokens: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        while i < n and line[i] in " \t\r\n":
            i += 1
        if i >= n:
            break
        ch = line[i]
        if ch == "#":
            break
        if ch in {"'", '"'}:
            quote = ch
            i += 1
            start = i
            while i < n:
                if line[i] == quote and (i + 1 == n or line[i + 1] in " \t\r\n"):
                    break
                i += 1
            tokens.append(line[start:i])
            i += 1
        else:
            start = i
            while i < n and line[i] not in " \t\r\n":
                i += 1
            tokens.append(line[start:i])
    return tokens


def _load_chains_from_mmcif(path: Path) -> list[list[StructureResidue]]:
    """Fast pure-Python mmCIF _atom_site parser extracting per-chain C-alpha residues."""
    chains: dict[str, list[StructureResidue]] = {}
    seen_res: dict[str, set[tuple[str, str]]] = {}

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        lines = handle.readlines()

    idx = 0
    n_lines = len(lines)
    while idx < n_lines:
        stripped = lines[idx].strip()
        if stripped != "loop_":
            idx += 1
            continue
        idx += 1
        cols: list[str] = []
        while idx < n_lines and lines[idx].lstrip().startswith("_"):
            cols.append(lines[idx].strip().split()[0])
            idx += 1
        if not cols or not any(c.startswith("_atom_site.") for c in cols):
            continue

        col_idx = {name: pos for pos, name in enumerate(cols)}
        i_group = col_idx.get("_atom_site.group_PDB")
        i_atom = col_idx.get("_atom_site.label_atom_id", col_idx.get("_atom_site.auth_atom_id"))
        i_alt = col_idx.get("_atom_site.label_alt_id")
        i_comp = col_idx.get("_atom_site.label_comp_id", col_idx.get("_atom_site.auth_comp_id"))
        i_chain = col_idx.get("_atom_site.auth_asym_id", col_idx.get("_atom_site.label_asym_id"))
        i_lseq = col_idx.get("_atom_site.label_seq_id")
        i_aseq = col_idx.get("_atom_site.auth_seq_id")
        i_seq = i_lseq if i_lseq is not None else i_aseq
        i_ins = col_idx.get("_atom_site.pdbx_PDB_ins_code")
        i_x = col_idx.get("_atom_site.Cartn_x")
        i_y = col_idx.get("_atom_site.Cartn_y")
        i_z = col_idx.get("_atom_site.Cartn_z")
        i_model = col_idx.get("_atom_site.pdbx_PDB_model_num")

        if None in {i_atom, i_comp, i_x, i_y, i_z}:
            continue

        first_model: str | None = None
        ncols = len(cols)
        while idx < n_lines:
            raw = lines[idx]
            s = raw.lstrip()
            if not s or s.startswith("#"):
                idx += 1
                continue
            if s.startswith("_") or s.startswith("loop_") or s.startswith("data_") or s.startswith("save_"):
                break
            toks = _tokenize_mmcif_line(raw)
            idx += 1
            while len(toks) < ncols and idx < n_lines:
                nxt = lines[idx].lstrip()
                if nxt.startswith("_") or nxt.startswith("loop_") or nxt.startswith("data_"):
                    break
                toks.extend(_tokenize_mmcif_line(lines[idx]))
                idx += 1
            if len(toks) < ncols:
                continue

            if i_model is not None:
                m = toks[i_model]
                if first_model is None:
                    first_model = m
                elif m != first_model:
                    continue

            atom_name = toks[i_atom]  # type: ignore[index]
            if atom_name != "CA":
                continue

            resname = toks[i_comp].upper()  # type: ignore[index]
            if i_group is not None:
                grp = toks[i_group]
                if grp == "HETATM" and resname != "MSE":
                    continue

            if i_alt is not None:
                alt = toks[i_alt]
                if alt not in {".", "?", "A", "1"}:
                    continue

            chain_id = toks[i_chain] if i_chain is not None else "A"
            seq_key = toks[i_seq] if i_seq is not None else ""
            if (not seq_key or seq_key in {".", "?"}) and i_aseq is not None:
                seq_key = toks[i_aseq]
            if not seq_key or seq_key in {".", "?"}:
                seq_key = str(len(chains.get(chain_id, ())) + 1)
            ins_code = toks[i_ins] if i_ins is not None else ""
            if ins_code in {".", "?"}:
                ins_code = ""
            rk = (seq_key, ins_code)
            seen = seen_res.setdefault(chain_id, set())
            if rk in seen:
                continue
            try:
                x_val = float(toks[i_x])  # type: ignore[index]
                y_val = float(toks[i_y])  # type: ignore[index]
                z_val = float(toks[i_z])  # type: ignore[index]
            except ValueError:
                continue
            seen.add(rk)
            chains.setdefault(chain_id, []).append(
                StructureResidue(
                    resname=resname,
                    aa=_aa3_to_1(resname),
                    resseq=_parse_int(seq_key),
                    icode=ins_code,
                    ca_coord=(x_val, y_val, z_val),
                )
            )
        break

    return [res_list for res_list in chains.values() if res_list]


def _load_chains_from_pdb(path: Path) -> list[list[StructureResidue]]:
    """Pure-Python PDB parser extracting per-chain C-alpha residues (model 1 only)."""
    chains: dict[str, list[StructureResidue]] = {}
    seen_res: dict[str, set[tuple[str, str]]] = {}

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break
            is_atom = line.startswith("ATOM  ")
            is_het = line.startswith("HETATM")
            if not (is_atom or is_het):
                continue
            if len(line) < 54:
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            alt = line[16:17].strip()
            if alt not in {"", "A", "1"}:
                continue
            resname = line[17:20].strip().upper()
            if is_het and resname != "MSE":
                continue
            chain_id = line[21:22].strip() or "A"
            resseq_str = line[22:26].strip()
            icode = line[26:27].strip()
            rk = (resseq_str, icode)
            seen = seen_res.setdefault(chain_id, set())
            if rk in seen:
                continue
            try:
                x_val = float(line[30:38])
                y_val = float(line[38:46])
                z_val = float(line[46:54])
            except ValueError:
                continue
            seen.add(rk)
            chains.setdefault(chain_id, []).append(
                StructureResidue(
                    resname=resname,
                    aa=_aa3_to_1(resname),
                    resseq=_parse_int(resseq_str),
                    icode=icode,
                    ca_coord=(x_val, y_val, z_val),
                )
            )
    return [res_list for res_list in chains.values() if res_list]


def load_structure_chains(path: str | Path) -> list[list[StructureResidue]]:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        return _load_chains_from_mmcif(p)
    if suffix in {".pdb", ".ent"}:
        return _load_chains_from_pdb(p)
    # Fallback sniff first non-empty line
    with p.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            s = line.strip()
            if s:
                if s.startswith("data_"):
                    return _load_chains_from_mmcif(p)
                return _load_chains_from_pdb(p)
    return []


def _has_residue_numbering_gap(residues: list[StructureResidue]) -> bool:
    """Check whether consecutive C-alpha residues have a discontinuity in sequence numbering.

    Only flags gaps when explicit integer resseq numbers jump by > 1 without insertion codes,
    which catches unresolved internal loops that would otherwise look adjacent if lengths matched.
    """
    for left, right in zip(residues, residues[1:]):
        if left.resseq is not None and right.resseq is not None:
            if right.resseq - left.resseq > 1 and not left.icode and not right.icode:
                return True
    return False


def _align_chain_strict_complete(
    chain: list[StructureResidue],
    full_sequence: str,
) -> ChainAlignment | None:
    """Return a ChainAlignment ONLY if the chain covers 100% of full_sequence with 0 missing residues and 0 gaps."""
    target_len = len(full_sequence)
    if target_len == 0 or len(chain) < target_len:
        return None
    chain_seq = "".join(r.aa for r in chain)

    # Exact 100% contiguous match (also handles expression tags on a complete experimental chain)
    start = chain_seq.find(full_sequence)
    if start < 0:
        return None
    matched_residues = chain[start : start + target_len]
    if _has_residue_numbering_gap(matched_residues):
        return None

    coords = np.asarray([r.ca_coord for r in matched_residues], dtype=np.float32)
    positions = list(range(1, target_len + 1))
    mode = "exact_full_length" if len(chain) == target_len else "exact_full_substring"
    return ChainAlignment(
        residues=matched_residues,
        coords=coords,
        sequence_positions=positions,
        sequence_length=target_len,
        aligned_residues=target_len,
        missing_residues=0,
        n_trim=0,
        c_trim=0,
        internal_gaps=0,
        alignment_mode=mode,
    )


def _align_chain_general(
    chain: list[StructureResidue],
    full_sequence: str,
) -> ChainAlignment | None:
    """Align a chain (experimental or predicted) to full_sequence and report exact missing/gap stats."""
    target_len = len(full_sequence)
    if target_len == 0 or not chain:
        return None

    strict = _align_chain_strict_complete(chain, full_sequence)
    if strict is not None:
        return strict

    chain_seq = "".join(r.aa for r in chain)
    # Exact substring of target inside chain or chain inside target
    if len(chain_seq) <= target_len:
        pos = full_sequence.find(chain_seq)
        if pos >= 0:
            seq_positions = list(range(pos + 1, pos + len(chain_seq) + 1))
            coords = np.asarray([r.ca_coord for r in chain], dtype=np.float32)
            return ChainAlignment(
                residues=chain,
                coords=coords,
                sequence_positions=seq_positions,
                sequence_length=target_len,
                aligned_residues=len(chain),
                missing_residues=target_len - len(chain),
                n_trim=pos,
                c_trim=target_len - (pos + len(chain)),
                internal_gaps=0,
                alignment_mode="substring",
            )

    # Same-length alignment (e.g., AlphaFold predicted model or 1-2 mutated point residues)
    if len(chain) == target_len:
        matches = sum(a == b for a, b in zip(full_sequence, chain_seq))
        if matches / float(target_len) >= 0.85 and not _has_residue_numbering_gap(chain):
            coords = np.asarray([r.ca_coord for r in chain], dtype=np.float32)
            return ChainAlignment(
                residues=chain,
                coords=coords,
                sequence_positions=list(range(1, target_len + 1)),
                sequence_length=target_len,
                aligned_residues=target_len,
                missing_residues=0,
                n_trim=0,
                c_trim=0,
                internal_gaps=0,
                alignment_mode="same_length",
            )

    # General sequence alignment via difflib (zero external dependencies)
    from difflib import SequenceMatcher

    matcher = SequenceMatcher(None, full_sequence, chain_seq, autojunk=False)
    aligned_res: list[StructureResidue] = []
    aligned_pos: list[int] = []
    for block in matcher.get_matching_blocks():
        if block.size <= 0:
            continue
        for offset in range(block.size):
            aligned_pos.append(block.a + offset + 1)
            aligned_res.append(chain[block.b + offset])
    if not aligned_res:
        return None
    coords = np.asarray([r.ca_coord for r in aligned_res], dtype=np.float32)
    internal_gaps = sum(1 for a, b in zip(aligned_pos, aligned_pos[1:]) if b - a > 1)
    return ChainAlignment(
        residues=aligned_res,
        coords=coords,
        sequence_positions=aligned_pos,
        sequence_length=target_len,
        aligned_residues=len(aligned_res),
        missing_residues=target_len - len(aligned_res),
        n_trim=aligned_pos[0] - 1,
        c_trim=target_len - aligned_pos[-1],
        internal_gaps=internal_gaps,
        alignment_mode="sequence_matcher",
    )


def _best_alignment(
    chains: list[list[StructureResidue]],
    full_sequence: str,
    *,
    strict_complete_only: bool = False,
) -> ChainAlignment | None:
    best: ChainAlignment | None = None
    best_key: tuple[int, int, int, int] | None = None
    for chain in chains:
        aln = (
            _align_chain_strict_complete(chain, full_sequence)
            if strict_complete_only
            else _align_chain_general(chain, full_sequence)
        )
        if aln is None:
            continue
        key = (
            1 if aln.is_strictly_complete else 0,
            aln.aligned_residues,
            -aln.internal_gaps,
            -aln.missing_residues,
        )
        if best is None or key > best_key:  # type: ignore[operator]
            best = aln
            best_key = key
    return best


def find_experimental_structure(
    crystal_dir: Path | None,
    uniprot_id: str,
    pdb_id: str | None = None,
) -> Path | None:
    if crystal_dir is None or not crystal_dir.exists():
        return None
    candidates: list[Path] = []
    if pdb_id:
        pdb_lower = pdb_id.lower()
        pdb_upper = pdb_id.upper()
        for suffix in (".cif", ".mmcif", ".pdb"):
            candidates.append(crystal_dir / f"{uniprot_id}_{pdb_lower}{suffix}")
            candidates.append(crystal_dir / f"{uniprot_id}_{pdb_upper}{suffix}")
            candidates.append(crystal_dir / f"{uniprot_id}_{pdb_id}{suffix}")
    for suffix in (".cif", ".mmcif", ".pdb"):
        candidates.append(crystal_dir / f"{uniprot_id}{suffix}")
    for path in candidates:
        if path.is_file():
            return path
    return None


def find_predicted_structure(
    predicted_dir: Path | None,
    uniprot_id: str,
    *,
    extra_predicted_dirs: Iterable[Path] = (),
    verified_alphafold_only_dir: Path | None = None,
) -> Path | None:
    """Locate a pure predicted structure file (never a grafted/completed crystal hybrid)."""
    search_dirs: list[Path] = []
    if predicted_dir is not None:
        search_dirs.append(predicted_dir)
    search_dirs.extend(extra_predicted_dirs)
    for root in search_dirs:
        if not root.exists():
            continue
        for name in (
            f"{uniprot_id}.cif",
            f"{uniprot_id}.pdb",
            f"{uniprot_id}.mmcif",
            f"AF-{uniprot_id}-F1-model_v6.cif",
            f"AF-{uniprot_id}-F1-model_v5.cif",
            f"AF-{uniprot_id}-F1-model_v4.cif",
        ):
            candidate = root / name
            if candidate.is_file():
                return candidate

    # Optional legacy storage fallback: accept ONLY files whose companion JSON explicitly
    # certifies mode starts with 'alphafold_only' (strictly rejecting grafted/completed hybrids).
    if verified_alphafold_only_dir is not None and verified_alphafold_only_dir.exists():
        import json

        for suffix in (".cif", ".pdb", ".mmcif"):
            candidate = verified_alphafold_only_dir / f"{uniprot_id}{suffix}"
            meta_path = Path(f"{candidate}.json")
            if candidate.is_file() and meta_path.is_file():
                try:
                    mode = str(json.loads(meta_path.read_text(encoding="utf-8")).get("mode", "")).lower()
                except Exception:
                    continue
                if mode.startswith("alphafold_only"):
                    return candidate
    return None


def select_structure_without_completion(
    sequence: str,
    *,
    crystal_path: str | Path | None = None,
    predicted_path: str | Path | None = None,
    min_experimental_coverage: float = 1.0,
    max_experimental_missing_residues: int = 0,
    max_experimental_internal_gaps: int = 0,
    min_predicted_coverage: float = 0.8,
) -> SelectedStructure | None:
    """Select an experimental or predicted structure WITHOUT any structure completion/grafting.

    Policy (strict complete experimental else predicted):
      1. If an experimental structure exists and satisfies strict completeness
         (default: 100% sequence coverage, 0 missing residues, 0 internal gaps, 0 terminal trims),
         use the experimental structure directly.
      2. Otherwise (no experimental structure or experimental structure is incomplete),
         use the predicted structure directly. Never graft or merge crystal + predicted structures.
    """
    full_seq = normalize_sequence(sequence)
    if not full_seq:
        return None

    exp_checked_path: str | None = None
    exp_missing: int | None = None
    exp_gaps: int | None = None
    strict_100 = (
        float(min_experimental_coverage) >= 1.0
        and int(max_experimental_missing_residues) == 0
        and int(max_experimental_internal_gaps) == 0
    )

    if crystal_path is not None and Path(crystal_path).is_file():
        cpath = Path(crystal_path)
        exp_checked_path = str(cpath)
        try:
            exp_chains = load_structure_chains(cpath)
            strict_aln = _best_alignment(exp_chains, full_seq, strict_complete_only=True)
            if strict_aln is not None:
                return SelectedStructure(
                    structure_path=cpath,
                    structure_source="experimental",
                    selection_reason="complete_experimental",
                    coords=strict_aln.coords,
                    sequence_positions=strict_aln.sequence_positions,
                    sequence_length=strict_aln.sequence_length,
                    aligned_residues=strict_aln.aligned_residues,
                    missing_residues=strict_aln.missing_residues,
                    internal_gaps=strict_aln.internal_gaps,
                    alignment_mode=strict_aln.alignment_mode,
                    experimental_checked_path=exp_checked_path,
                    experimental_missing_residues=0,
                    experimental_internal_gaps=0,
                )
            general_aln = _best_alignment(exp_chains, full_seq, strict_complete_only=False)
            if general_aln is not None:
                exp_missing = general_aln.missing_residues
                exp_gaps = general_aln.internal_gaps
                if (
                    not strict_100
                    and general_aln.sequence_coverage >= float(min_experimental_coverage)
                    and general_aln.missing_residues <= int(max_experimental_missing_residues)
                    and general_aln.internal_gaps <= int(max_experimental_internal_gaps)
                ):
                    return SelectedStructure(
                        structure_path=cpath,
                        structure_source="experimental",
                        selection_reason="complete_experimental",
                        coords=general_aln.coords,
                        sequence_positions=general_aln.sequence_positions,
                        sequence_length=general_aln.sequence_length,
                        aligned_residues=general_aln.aligned_residues,
                        missing_residues=general_aln.missing_residues,
                        internal_gaps=general_aln.internal_gaps,
                        alignment_mode=general_aln.alignment_mode,
                        experimental_checked_path=exp_checked_path,
                        experimental_missing_residues=exp_missing,
                        experimental_internal_gaps=exp_gaps,
                    )
        except Exception as exc:
            logging.debug("Failed to parse experimental structure %s: %s", cpath, exc)

    if predicted_path is not None and Path(predicted_path).is_file():
        ppath = Path(predicted_path)
        try:
            pred_chains = load_structure_chains(ppath)
            pred_aln = _best_alignment(pred_chains, full_seq, strict_complete_only=False)
            if pred_aln is not None and pred_aln.sequence_coverage >= float(min_predicted_coverage):
                reason = (
                    "incomplete_experimental_fallback_to_predicted"
                    if exp_checked_path is not None
                    else "no_experimental_structure"
                )
                return SelectedStructure(
                    structure_path=ppath,
                    structure_source="predicted",
                    selection_reason=reason,
                    coords=pred_aln.coords,
                    sequence_positions=pred_aln.sequence_positions,
                    sequence_length=pred_aln.sequence_length,
                    aligned_residues=pred_aln.aligned_residues,
                    missing_residues=pred_aln.missing_residues,
                    internal_gaps=pred_aln.internal_gaps,
                    alignment_mode=pred_aln.alignment_mode,
                    experimental_checked_path=exp_checked_path,
                    experimental_missing_residues=exp_missing,
                    experimental_internal_gaps=exp_gaps,
                )
        except Exception as exc:
            logging.debug("Failed to parse predicted structure %s: %s", ppath, exc)

    return None
