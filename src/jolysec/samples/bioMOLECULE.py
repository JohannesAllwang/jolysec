"""Biomolecules for interpreting UV/SAXS deconvolution results.

Units: c [g/L = mg/mL], I0 [1/cm], epsilon [1/(M cm)], volume [A^3],
SLD [1/A^2], UV wavelength [nm], Rg [nm].
"""
from collections import Counter
from dataclasses import dataclass, field
from typing import ClassVar

from io import StringIO
from urllib.request import urlopen
from urllib.error import HTTPError, URLError

import numpy as np
from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from scipy.constants import Avogadro as NA

R_E = 2.8179403e-5          # classical electron radius [A]
Z = dict(H=1, C=6, N=7, O=8, P=15, S=16)
MASS = dict(H=1.008, C=12.011, N=14.007, O=15.999, P=30.974, S=32.06)


def _f(C, H, N, O, P=0, S=0):
    return Counter(C=C, H=H, N=N, O=O, P=P, S=S)


# residues inside a chain
AA = {"A": _f(3,5,1,1), "R": _f(6,12,4,1), "N": _f(4,6,2,2), "D": _f(4,5,1,3),
      "C": _f(3,5,1,1,S=1), "E": _f(5,7,1,3), "Q": _f(5,8,2,2), "G": _f(2,3,1,1),
      "H": _f(6,7,3,1), "I": _f(6,11,1,1), "L": _f(6,11,1,1), "K": _f(6,12,2,1),
      "M": _f(5,9,1,1,S=1), "F": _f(9,9,1,1), "P": _f(5,7,1,1), "S": _f(3,5,1,2),
      "T": _f(4,7,1,2), "W": _f(11,10,2,1), "Y": _f(9,9,1,2), "V": _f(5,9,1,1)}
NT = {"A": _f(10,12,5,5,1), "C": _f(9,12,3,6,1),
      "G": _f(10,12,5,6,1), "T": _f(10,13,2,7,1)}

# DNA nearest-neighbour epsilon260 [1/(mM cm)]
MONO = dict(A=15.4, C=7.4, G=11.5, T=8.7)
_nn = "27.4 21.2 25.0 22.8 21.2 14.6 18.0 15.2 25.2 17.6 21.6 20.0 23.4 16.2 19.0 16.8"
DIMER = dict(zip((a + b for a in "ACGT" for b in "ACGT"), map(float, _nn.split())))

_three = dict(zip("ALA ARG ASN ASP CYS GLU GLN GLY HIS ILE LEU LYS MET PHE PRO "
                  "SER THR TRP TYR VAL".split(), "ARNDCEQGHILKMFPSTWYV"))
_three.update(HID="H", HIE="H", HIP="H", HSD="H", HSE="H", HSP="H", CYX="C",
              CYM="C", ASH="D", GLH="E", LYN="K", MSE="M")
_skip = {"HOH", "WAT", "SOL", "TIP3", "NA", "CL", "K", "MG", "NA+", "CL-",
         "ACE", "NME", "NH2"}


@dataclass
class bioMOLECULE:
    chains: tuple = ()
    name: str = "unnamed"
    vbar: float = None                 # cm^3/g, default set by subclass
    volume: float = None               # A^3, overrides vbar
    epsilon: dict = field(default_factory=dict)   # {nm: value}, overrides
    solvent_SLD: float = 9.47e-6
    rg_nm: float = None                # from coordinates, if built from PDB

    default_vbar: ClassVar[float] = None
    residues: ClassVar[dict] = None

    def __post_init__(self):
        if isinstance(self.chains, str):
            self.chains = (self.chains,)
        self.chains = tuple("".join(c.split()).upper().rstrip("*") for c in self.chains)
        if not self.chains:
            raise ValueError("No sequence given")
        bad = set("".join(self.chains)) - set(self.residues)
        if bad:
            raise ValueError(f"Unsupported residues: {sorted(bad)}")
        if self.vbar is None:
            self.vbar = self.default_vbar

    # ---------- constructors ----------
    @classmethod
    def from_fasta(cls, path, record_id=None, copies=1, **kwargs):
        """All records (or one) as a single assembly, times `copies`."""
        recs = [r for r in SeqIO.parse(path, "fasta")
                if record_id is None or r.id == record_id]
        if not recs:
            raise ValueError(f"No matching record in {path}")
        kwargs.setdefault("name", recs[0].id)
        return cls(tuple(str(r.seq) for r in recs) * copies, **kwargs)


    def get_one(nm):
        one = nm[1] if nm[0] == "D" and len(nm) > 1 else None
        return one

    @classmethod
    def from_pdb(cls, path, **kwargs):
        """PDB or GRO. Only resolved residues are counted: prefer FASTA
        if the structure has gaps."""
        import mdtraj as md
        traj = md.load(str(path))[0]
        chains, atoms = [], []
        for chain in traj.topology.chains:
            seq = ""
            for res in chain.residues:
                nm = res.name.upper()
                if nm in _skip:
                    continue
                one = cls.get_one(cls, nm)
                if one not in cls.residues:
                    print(
                        f"Skipping {nm}"
                        f"Cannot use residue {nm} in {cls.__name__}"
                    )
                    continue
                seq += one
                atoms += [a.index for a in res.atoms]
                if cls.residues is NT and nm.endswith("3"):   # GRO has no chain IDs
                    chains.append(seq)
                    seq = ""
            if seq:
                chains.append(seq)
        sel = traj.atom_slice(atoms)
        masses = np.array([a.element.mass for a in sel.topology.atoms])
        kwargs.setdefault("rg_nm", float(md.compute_rg(sel, masses=masses)[0]))
        return cls(tuple(chains), **kwargs)

    # ---------- physical properties ----------
    def composition(self):
        raise NotImplementedError

    def get_Mw(self):
        return sum(MASS[e] * n for e, n in self.composition().items())

    get_MW = get_Mw

    def get_volume(self):
        return self.volume or self.get_Mw() * self.vbar / NA * 1e24

    def get_vbar(self):
        return self.get_volume() * 1e-24 * NA / self.get_Mw()

    def get_SLD(self):
        electrons = sum(Z[e] * n for e, n in self.composition().items())
        return R_E * electrons / self.get_volume()

    def get_delta_rho(self):
        return self.get_SLD() - self.solvent_SLD

    def get_epsilon(self, wl=280):
        if wl in self.epsilon:
            return self.epsilon[wl]
        return self._epsilon_from_sequence(wl)

    def _epsilon_from_sequence(self, wl):
        raise ValueError(f"No epsilon at {wl} nm: pass epsilon={{{wl}: value}}")

    # ---------- interpretation ----------
    def get_I0m(self):
        """I0 / c  [(1/cm) / (g/L)]"""
        contrast = self.get_delta_rho() * 1e16            # cm^-2
        V = self.get_volume() * 1e-24                     # cm^3
        return (contrast * V) ** 2 * NA / (1000 * self.get_Mw())

    def I0_from_c(self, c):
        return c * self.get_I0m()

    def c_from_I0(self, I0):
        return I0 / self.get_I0m()

    def c_from_UV(self, A, wl, pathlength_cm=1.0):
        return A * self.get_Mw() / (self.get_epsilon(wl) * pathlength_cm)

    def interpret(self, I0, A, wl, pathlength_cm=1.0, rg_nm=None):
        """One deconvolved component: I0 and absorbance at the same frame.
        oligomer = apparent mass / mass of this molecule."""
        c = self.c_from_UV(A, wl, pathlength_cm)
        n = I0 / (c * self.get_I0m())
        out = {"c_g_per_L": c, "Mw_app": n * self.get_Mw(), "oligomer": n}
        if rg_nm is not None and self.rg_nm is not None:
            out["rg_ratio"] = rg_nm / self.rg_nm
        return out


@dataclass
class PROTEIN(bioMOLECULE):
    cys_oxidized: bool = False
    default_vbar: ClassVar[float] = 0.733
    residues: ClassVar[dict] = AA

    _three = _three

    def composition(self):
        total = Counter()
        for seq in self.chains:
            for r in seq:
                total.update(AA[r])
            total.update(H=2, O=1)
        return total

    def get_one(self, nm):
        one = self._three.get(nm)
        return one

    def get_Mw(self):
        return sum(ProteinAnalysis(s).molecular_weight() for s in self.chains)

    get_MW = get_Mw

    def _epsilon_from_sequence(self, wl=280):
        if wl != 280:
            return super()._epsilon_from_sequence(wl)
        i = int(self.cys_oxidized)
        return sum(ProteinAnalysis(s).molar_extinction_coefficient()[i]
                   for s in self.chains)

    def summary(self):
        mw = self.get_Mw()
        print(f"{self.name}: MW {mw:.1f} Da")
        for label, i in (("reduced", 0), ("oxidized", 1)):
            eps = sum(ProteinAnalysis(s).molar_extinction_coefficient()[i]
                      for s in self.chains)
            print(f"  {label}: eps280 {eps} /M/cm, A280(1 g/L) {eps / mw:.4f}")
        I0m = self.get_I0m()
        print(f"I0m: {I0m} cm^2mg-1")

    @classmethod
    def from_uniprot(cls, accession, **kwargs):
        """Load the canonical full-length sequence from UniProt."""
        url = f"https://rest.uniprot.org/uniprotkb/{accession}.fasta"
        try:
            with urlopen(url, timeout=30) as response:
                fasta = response.read().decode()
        except (HTTPError, URLError) as exc:
            raise ValueError(
                f"Could not retrieve UniProt accession {accession}"
            ) from exc
        record = SeqIO.read(StringIO(fasta), "fasta")
        kwargs.setdefault("name", accession)
        return cls(str(record.seq), **kwargs)

    @classmethod
    def from_rcsb(cls, pdb_id, **kwargs):
        """Load an experimentally resolved structure from RCSB."""
        import tempfile
        from pathlib import Path
        pdb_id = pdb_id.upper()
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        try:
            with urlopen(url, timeout=60) as response:
                pdb_data = response.read()
        except (HTTPError, URLError) as exc:
            raise ValueError(
                f"Could not retrieve PDB entry {pdb_id}"
            ) from exc
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{pdb_id}.pdb"
            path.write_bytes(pdb_data)
            kwargs.setdefault("name", pdb_id)
            return cls.from_pdb(path, **kwargs)

    @classmethod
    def from_alphafold(cls, accession, **kwargs):
        """Load the AlphaFold DB predicted structure for a UniProt accession.
        Uses the latest available model and downloads its mmCIF file.
        """
        import json
        import tempfile
        from pathlib import Path
        accession = accession.upper()
        # Retrieve prediction metadata
        url = f"https://alphafold.ebi.ac.uk/api/prediction/{accession}"
        try:
            with urlopen(url, timeout=30) as response:
                predictions = json.loads(response.read().decode())
        except (HTTPError, URLError) as exc:
            raise ValueError(
                f"Could not retrieve AlphaFold predictions for {accession}"
            ) from exc
        if not predictions:
            raise ValueError(
                f"No AlphaFold prediction available for {accession}"
            )
        # Prefer the canonical monomer model, not a complex or third-party model
        predictions = [
            p for p in predictions
            if p.get("providerId") == "GDM"
            and not p.get("isComplex", False)
        ]
        if not predictions:
            raise ValueError(
                f"No canonical AlphaFold monomer found for {accession}"
            )
        # Prefer the full-length model
        prediction = max(
            predictions,
            key=lambda p: (
                p.get("sequenceEnd", 0) - p.get("sequenceStart", 0),
                p.get("latestVersion", 0),
            ),
        )
        cif_url = prediction["cifUrl"]
        try:
            with urlopen(cif_url, timeout=60) as response:
                cif_data = response.read()
        except (HTTPError, URLError) as exc:
            raise ValueError(
                f"Could not download AlphaFold model for {accession}"
            ) from exc
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{accession}.cif"
            path.write_bytes(cif_data)
            kwargs.setdefault("name", accession)
            return cls.from_pdb(path, **kwargs)


@dataclass
class DNA(bioMOLECULE):
    """chains: one strand each, e.g. ('ACAC', 'GTGT') with duplex=True."""
    duplex: bool = False
    default_vbar: ClassVar[float] = 0.55
    residues: ClassVar[dict] = NT

    def composition(self):
        total = Counter()
        for seq in self.chains:
            for r in seq:
                total.update(NT[r])
            total.update(H=1)                 # 5'-OH and 3'-OH ends
            total.subtract(O=2, P=1)
        return total

    def _epsilon_from_sequence(self, wl=280):
        if wl != 260:
            return super()._epsilon_from_sequence(wl)
        eps = 0.0
        for s in self.chains:
            if len(s) == 1:
                eps += MONO[s]
                continue
            eps += sum(DIMER[s[i:i+2]] for i in range(len(s) - 1))
            eps -= sum(MONO[b] for b in s[1:-1])
        if self.duplex:
            bases = "".join(self.chains)
            gc = sum(b in "GC" for b in bases) / len(bases)
            eps *= 1 - (0.287 * (1 - gc) + 0.059 * gc)
        return eps * 1000


def load_ac6():
    return DNA("ACACACACACAC", name="AC6")


def load_gt6():
    return DNA("GTGTGTGTGTGT", name="GT6")


def load_ac6gt6():
    return DNA(("ACACACACACAC", "GTGTGTGTGTGT"), name="AC6GT6", duplex=True)


def load_bsa():
    from importlib.resources import files
    return PROTEIN.from_pdb(files("jolysec.data") / "bsa.gro", name="BSA",
                            epsilon={280: 43824})
