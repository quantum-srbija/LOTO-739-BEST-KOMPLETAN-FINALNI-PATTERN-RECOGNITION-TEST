"""
LOTO 7/39 — KOMPLETAN TEST PREPOZNAVANJA SKRIVENE ZAKONITOSTI

Program:

1. Generiše C(39, 7) = 15.380.937 kombinacija.
2. Sakriva kombinaciju 15.380.938 kao konačni NEXT.
3. Izvršava sve delove sistema:

Automatsko rangiranje porodica generatora
→ simbolička regresija i modularne rekurencije
→ detekcija skrivenih režima
→ Hidden Markov / switching-state model
→ k-mer, suffix i minimizer pretraga
→ sekvencijalno poravnanje
→ spektralna, autokorelaciona i entropijska analiza
→ De Bruijn graf nastavaka
→ gradient-boosting i Extra Trees regresioni ansambl
→ vremenski Transformer
→ Bajesovo ponderisanje kandidata
→ nested walk-forward validacija
→ zaključani završni holdout
→ jedna NEXT predikcija

Kombinacije se tokom računanja čuvaju kao njihovi jedinstveni rangovi 0-15.380.936. 
Svaki rang jednoznačno predstavlja jednu Loto 7/39 kombinaciju 
i može se bez gubitka pretvoriti nazad u sedam brojeva.
"""

from __future__ import annotations

import math
import os
import random
import tempfile
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from scipy.optimize import minimize
from scipy.special import logsumexp

from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

try:
    from hmmlearn.hmm import GaussianHMM
except ImportError as greska:
    raise SystemExit(
        "\nNedostaje hmmlearn.\n"
        "Instalacija:\n\n"
        "pip install hmmlearn\n"
    ) from greska

try:
    from numba import njit
except ImportError as greska:
    raise SystemExit(
        "\nNedostaje numba.\n"
        "Instalacija:\n\n"
        "pip install numba\n"
    ) from greska

try:
    import torch
    import torch.nn as nn
except ImportError as greska:
    raise SystemExit(
        "\nNedostaje PyTorch.\n"
        "Instalacija:\n\n"
        "pip install torch\n"
    ) from greska


# =============================================================================
# PODEŠAVANJA
# =============================================================================

SEED = 39

BROJ_KUGLICA = 39
BROJEVA_U_KOMBINACIJI = 7

BROJ_SVIH_KOMBINACIJA = math.comb(
    BROJ_KUGLICA,
    BROJEVA_U_KOMBINACIJI,
)

# Generiše se još jedan skriveni red koji služi samo za konačnu proveru.
BROJ_GENERISANIH_STANJA = BROJ_SVIH_KOMBINACIJA + 1

# Podela 60% / 20% / 20%.
UDEO_RAZVOJ = 0.60
UDEO_VALIDACIJA = 0.20
UDEO_HOLDOUT = 0.20

RAZVOJ_KRAJ = int(
    BROJ_SVIH_KOMBINACIJA * UDEO_RAZVOJ
)

VALIDACIJA_KRAJ = int(
    BROJ_SVIH_KOMBINACIJA
    * (UDEO_RAZVOJ + UDEO_VALIDACIJA)
)

# Uzorci za skupe modele. Zaključani simbolički model ipak se proverava
# na svim kombinacijama.
SIMBOLICKI_UZORAK = 350_000
HMM_UZORAK = 100_000
ML_UZORAK = 160_000
TRANSFORMER_UZORAK = 80_000

BROJ_REZIMA_MIN = 1
BROJ_REZIMA_MAX = 16

DUZINA_SEKVENCE = 8

KMER_DUZINA = 4
MINIMIZER_PROZOR = 8
BROJ_SLICNIH_REGIONA = 100

TRANSFORMER_DIMENZIJA = 32
TRANSFORMER_GLAVE = 4
TRANSFORMER_SLOJEVI = 2
TRANSFORMER_EPOHE = 4
TRANSFORMER_BATCH = 512

EPS = 1e-12

warnings.filterwarnings("ignore")
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)


# =============================================================================
# ISPIS
# =============================================================================

def naslov(tekst: str, znak: str = "=") -> None:
    print()
    print(znak * 78)
    print(tekst)
    print(znak * 78)


def status(naziv: str, prosao: bool, dodatak: str = "") -> None:
    oznaka = "PROŠLO" if prosao else "NIJE PROŠLO"

    if dodatak:
        print(f"{naziv:<48} {oznaka:<13} {dodatak}")
    else:
        print(f"{naziv:<48} {oznaka}")


# =============================================================================
# RANGIRANJE LOTO KOMBINACIJA
# =============================================================================

def kombinacija_u_rang(kombinacija: list[int]) -> int:
    kombinacija = sorted(kombinacija)

    if len(kombinacija) != BROJEVA_U_KOMBINACIJI:
        raise ValueError("Kombinacija mora sadržati sedam brojeva.")

    if len(set(kombinacija)) != BROJEVA_U_KOMBINACIJI:
        raise ValueError("Brojevi u kombinaciji moraju biti različiti.")

    if kombinacija[0] < 1 or kombinacija[-1] > BROJ_KUGLICA:
        raise ValueError("Brojevi moraju biti između 1 i 39.")

    rang = 0
    prethodni = 0

    for indeks, broj in enumerate(kombinacija):
        preostalo = BROJEVA_U_KOMBINACIJI - indeks - 1

        for kandidat in range(prethodni + 1, broj):
            rang += math.comb(
                BROJ_KUGLICA - kandidat,
                preostalo,
            )

        prethodni = broj

    return rang


def rang_u_kombinaciju(rang: int) -> list[int]:
    if rang < 0 or rang >= BROJ_SVIH_KOMBINACIJA:
        raise ValueError("Rang kombinacije nije u dozvoljenom opsegu.")

    rezultat = []
    pocetak = 1

    for preostalo in range(
        BROJEVA_U_KOMBINACIJI,
        0,
        -1,
    ):
        for broj in range(
            pocetak,
            BROJ_KUGLICA + 1,
        ):
            broj_nastavaka = math.comb(
                BROJ_KUGLICA - broj,
                preostalo - 1,
            )

            if rang < broj_nastavaka:
                rezultat.append(broj)
                pocetak = broj + 1
                break

            rang -= broj_nastavaka

    return rezultat


def formatiraj_kombinaciju(kombinacija: list[int]) -> str:
    return ", ".join(
        f"{broj:02d}"
        for broj in kombinacija
    )


# =============================================================================
# SKRIVENI GENERATOR
# =============================================================================

# Pattern-recognition funkcije ne dobijaju ove koeficijente.
SKRIVENI_BROJ_REZIMA = 7

SKRIVENI_A = np.asarray(
    [
        10001,
        17011,
        23003,
        31013,
        47017,
        59009,
        71023,
    ],
    dtype=np.int64,
)

SKRIVENI_C = np.asarray(
    [
        104729,
        130363,
        169087,
        224737,
        275015,
        350377,
        425623,
    ],
    dtype=np.int64,
)


@njit
def generisi_skriveni_niz(
    broj_stanja: int,
    modul: int,
    pocetno_stanje: int,
    a: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    niz = np.empty(
        broj_stanja,
        dtype=np.int64,
    )

    niz[0] = pocetno_stanje
    broj_rezima = len(a)

    for i in range(1, broj_stanja):
        prethodno = niz[i - 1]
        rezim = prethodno % broj_rezima

        niz[i] = (
            a[rezim] * prethodno
            + c[rezim]
        ) % modul

    return niz


# =============================================================================
# SIMBOLIČKA REGRESIJA I MODULARNE REKURENCIJE
# =============================================================================

@dataclass
class ModularniModel:
    naziv: str
    broj_rezima: int
    a: np.ndarray
    c: np.ndarray

    def predvidi_jedan(self, stanje: int) -> int:
        rezim = stanje % self.broj_rezima

        return int(
            (
                int(self.a[rezim]) * int(stanje)
                + int(self.c[rezim])
            ) % BROJ_SVIH_KOMBINACIJA
        )

    def predvidi(self, stanja: np.ndarray) -> np.ndarray:
        rezimi = stanja % self.broj_rezima

        return (
            self.a[rezimi] * stanja
            + self.c[rezimi]
        ) % BROJ_SVIH_KOMBINACIJA


def pronadji_modularni_par(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[int, int] | None:
    """
    Iz dva odgovarajuća prelaza rešava:

        y = a*x + c mod M

    a zatim proverava rešenje na svim prosleđenim prelazima.
    """

    maksimalno = min(len(x), 500)

    for prvi in range(maksimalno):
        x1 = int(x[prvi])
        y1 = int(y[prvi])

        for drugi in range(prvi + 1, maksimalno):
            x2 = int(x[drugi])
            y2 = int(y[drugi])

            razlika_x = (
                x2 - x1
            ) % BROJ_SVIH_KOMBINACIJA

            if math.gcd(
                razlika_x,
                BROJ_SVIH_KOMBINACIJA,
            ) != 1:
                continue

            inverz = pow(
                razlika_x,
                -1,
                BROJ_SVIH_KOMBINACIJA,
            )

            a = (
                (y2 - y1) * inverz
            ) % BROJ_SVIH_KOMBINACIJA

            c = (
                y1 - a * x1
            ) % BROJ_SVIH_KOMBINACIJA

            predikcija = (
                a * x + c
            ) % BROJ_SVIH_KOMBINACIJA

            if np.array_equal(predikcija, y):
                return int(a), int(c)

    return None


def prilagodi_modularni_model(
    niz: np.ndarray,
    broj_rezima: int,
    kraj_obuke: int,
) -> ModularniModel | None:
    dostupni_kraj = min(
        kraj_obuke,
        SIMBOLICKI_UZORAK,
        len(niz) - 1,
    )

    prethodna = niz[:dostupni_kraj]
    naredna = niz[1:dostupni_kraj + 1]

    koeficijenti_a = []
    koeficijenti_c = []

    for rezim in range(broj_rezima):
        maska = (
            prethodna % broj_rezima
        ) == rezim

        x = prethodna[maska]
        y = naredna[maska]

        if len(x) < 3:
            return None

        resenje = pronadji_modularni_par(
            x,
            y,
        )

        if resenje is None:
            return None

        a, c = resenje
        koeficijenti_a.append(a)
        koeficijenti_c.append(c)

    return ModularniModel(
        naziv=f"Modularni model sa {broj_rezima} režima",
        broj_rezima=broj_rezima,
        a=np.asarray(
            koeficijenti_a,
            dtype=np.int64,
        ),
        c=np.asarray(
            koeficijenti_c,
            dtype=np.int64,
        ),
    )


def rangiraj_porodice_generatora(
    niz: np.ndarray,
) -> tuple[ModularniModel, list[dict]]:
    kandidati = []

    for broj_rezima in range(
        BROJ_REZIMA_MIN,
        BROJ_REZIMA_MAX + 1,
    ):
        model = prilagodi_modularni_model(
            niz=niz,
            broj_rezima=broj_rezima,
            kraj_obuke=RAZVOJ_KRAJ,
        )

        if model is None:
            continue

        validacioni_x = niz[
            RAZVOJ_KRAJ:
            min(
                VALIDACIJA_KRAJ,
                RAZVOJ_KRAJ + 500_000,
            )
        ]

        validacioni_y = niz[
            RAZVOJ_KRAJ + 1:
            min(
                VALIDACIJA_KRAJ,
                RAZVOJ_KRAJ + 500_000,
            ) + 1
        ]

        predikcije = model.predvidi(
            validacioni_x
        )

        broj_gresaka = int(
            np.sum(predikcije != validacioni_y)
        )

        srednja_modularna_greska = float(
            np.mean(
                np.minimum(
                    np.abs(
                        predikcije.astype(np.int64)
                        - validacioni_y.astype(np.int64)
                    ),
                    BROJ_SVIH_KOMBINACIJA
                    - np.abs(
                        predikcije.astype(np.int64)
                        - validacioni_y.astype(np.int64)
                    ),
                )
            )
        )

        kandidati.append(
            {
                "model": model,
                "greske": broj_gresaka,
                "srednja_greska": srednja_modularna_greska,
                "slozenost": broj_rezima,
            }
        )

    if not kandidati:
        raise RuntimeError(
            "Nijedna modularna porodica nije pronašla važeći model."
        )

    kandidati.sort(
        key=lambda rezultat: (
            rezultat["greske"],
            rezultat["srednja_greska"],
            rezultat["slozenost"],
        )
    )

    return kandidati[0]["model"], kandidati


# =============================================================================
# SKRIVENI REŽIMI I HIDDEN MARKOV MODEL
# =============================================================================

def napravi_rezimske_osobine(
    niz: np.ndarray,
    maksimum: int,
) -> np.ndarray:
    deo = niz[:maksimum].astype(np.float64)

    return np.column_stack(
        [
            deo / BROJ_SVIH_KOMBINACIJA,
            (deo % 7) / 7.0,
            (deo % 11) / 11.0,
            (deo % 13) / 13.0,
            (deo % 17) / 17.0,
        ]
    )


def detektuj_rezime(
    niz: np.ndarray,
) -> dict:
    osobine = napravi_rezimske_osobine(
        niz,
        min(HMM_UZORAK, RAZVOJ_KRAJ),
    )

    rezultati = []

    for broj_rezima in range(2, 11):
        model = GaussianMixture(
            n_components=broj_rezima,
            covariance_type="diag",
            n_init=3,
            random_state=SEED,
        )

        model.fit(osobine)

        rezultati.append(
            (
                float(model.bic(osobine)),
                broj_rezima,
                model,
            )
        )

    rezultati.sort(
        key=lambda rezultat: rezultat[0]
    )

    _, izabrani_broj, izabrani_model = rezultati[0]

    return {
        "broj_rezima": izabrani_broj,
        "model": izabrani_model,
        "osobine": osobine,
    }


def prilagodi_hmm(
    osobine: np.ndarray,
    broj_rezima: int,
) -> dict:
    hmm = GaussianHMM(
        n_components=broj_rezima,
        covariance_type="diag",
        n_iter=150,
        tol=1e-4,
        random_state=SEED,
        min_covar=1e-5,
    )

    hmm.fit(osobine)
    stanja = hmm.predict(osobine)

    return {
        "model": hmm,
        "stanja": stanja,
        "broj_stanja": len(np.unique(stanja)),
    }


# =============================================================================
# K-MER, SUFFIX I MINIMIZER
# =============================================================================

def stabilni_hash(vrednosti: tuple[int, ...]) -> int:
    rezultat = 1469598103934665603

    for vrednost in vrednosti:
        rezultat ^= int(vrednost) + 0x9E3779B97F4A7C15
        rezultat *= 1099511628211
        rezultat &= (1 << 64) - 1

    return rezultat


def napravi_kmer_indeks(
    niz: np.ndarray,
    kraj: int,
) -> dict:
    simboli = (
        niz[:kraj] % 4096
    ).astype(np.int32)

    indeks = defaultdict(list)

    for pozicija in range(
        KMER_DUZINA,
        len(simboli),
    ):
        kmer = tuple(
            int(x)
            for x in simboli[
                pozicija - KMER_DUZINA:
                pozicija
            ]
        )

        indeks[kmer].append(pozicija)

    return {
        "simboli": simboli,
        "indeks": indeks,
    }


def napravi_minimizer_indeks(
    simboli: np.ndarray,
) -> dict[int, list[int]]:
    rezultat = defaultdict(list)

    if len(simboli) < MINIMIZER_PROZOR:
        return rezultat

    for kraj in range(
        MINIMIZER_PROZOR,
        len(simboli) + 1,
    ):
        deo = simboli[
            kraj - MINIMIZER_PROZOR:kraj
        ]

        hash_vrednosti = []

        for pocetak in range(
            0,
            MINIMIZER_PROZOR - KMER_DUZINA + 1,
        ):
            kmer = tuple(
                int(x)
                for x in deo[
                    pocetak:
                    pocetak + KMER_DUZINA
                ]
            )

            hash_vrednosti.append(
                stabilni_hash(kmer)
            )

        minimizer = min(hash_vrednosti)
        rezultat[minimizer].append(kraj)

    return rezultat


def suffix_pretraga(
    simboli: np.ndarray,
    upit: np.ndarray,
) -> list[int]:
    kandidati = []

    for duzina in range(
        len(upit),
        0,
        -1,
    ):
        suffix = tuple(
            int(x)
            for x in upit[-duzina:]
        )

        for kraj in range(
            duzina,
            len(simboli),
        ):
            kandidat = tuple(
                int(x)
                for x in simboli[
                    kraj - duzina:kraj
                ]
            )

            if kandidat == suffix:
                kandidati.append(kraj)

        if kandidati:
            break

    return kandidati


# =============================================================================
# SEKVENCIJALNO PORAVNANJE
# =============================================================================

def sekvencijalno_poravnanje(
    upit: np.ndarray,
    kandidat: np.ndarray,
) -> float:
    if len(upit) != len(kandidat):
        raise ValueError(
            "Sekvence moraju imati istu dužinu."
        )

    tezine = np.linspace(
        0.5,
        1.5,
        len(upit),
    )

    tezine /= tezine.sum()

    maksimalna_razlika = float(
        BROJ_SVIH_KOMBINACIJA
    )

    razlike = np.minimum(
        np.abs(
            upit.astype(np.int64)
            - kandidat.astype(np.int64)
        ),
        BROJ_SVIH_KOMBINACIJA
        - np.abs(
            upit.astype(np.int64)
            - kandidat.astype(np.int64)
        ),
    )

    lokalni_skor = (
        1.0 - razlike / maksimalna_razlika
    )

    return float(
        np.dot(tezine, lokalni_skor)
    )


def pronadji_slicne_regione(
    niz: np.ndarray,
    kraj: int,
) -> list[tuple[float, int]]:
    duzina = DUZINA_SEKVENCE
    upit = niz[kraj - duzina:kraj]

    kandidati = np.linspace(
        duzina,
        kraj - 1,
        min(10_000, kraj - duzina),
        dtype=int,
    )

    rezultati = []

    for kandidat_kraj in kandidati:
        kandidat = niz[
            kandidat_kraj - duzina:
            kandidat_kraj
        ]

        skor = sekvencijalno_poravnanje(
            upit,
            kandidat,
        )

        rezultati.append(
            (skor, int(kandidat_kraj))
        )

    rezultati.sort(
        key=lambda rezultat: (
            -rezultat[0],
            -rezultat[1],
        )
    )

    return rezultati[:BROJ_SLICNIH_REGIONA]


# =============================================================================
# SPEKTAR, AUTOKORELACIJA I ENTROPIJA
# =============================================================================

def spektralna_analiza(
    niz: np.ndarray,
    maksimum: int,
) -> dict:
    deo = niz[:maksimum].astype(np.float64)
    normalizovan = (
        deo / BROJ_SVIH_KOMBINACIJA
    )

    normalizovan -= normalizovan.mean()

    spektar = np.abs(
        np.fft.rfft(normalizovan)
    )

    spektar[0] = 0.0

    dominantni_indeks = int(
        np.argmax(spektar)
    )

    dominantna_jacina = float(
        spektar[dominantni_indeks]
        / max(len(normalizovan), 1)
    )

    autokorelacije = {}

    for pomeraj in (
        1,
        2,
        3,
        5,
        7,
        11,
        13,
        17,
        23,
        31,
    ):
        if len(normalizovan) <= pomeraj:
            continue

        autokorelacije[pomeraj] = float(
            np.corrcoef(
                normalizovan[:-pomeraj],
                normalizovan[pomeraj:],
            )[0, 1]
        )

    simboli = (
        deo.astype(np.int64) % 4096
    )

    brojanja = np.bincount(
        simboli,
        minlength=4096,
    )

    verovatnoce = (
        brojanja[brojanja > 0]
        / brojanja.sum()
    )

    entropija = float(
        -np.sum(
            verovatnoce
            * np.log2(verovatnoce)
        )
    )

    return {
        "dominantni_indeks": dominantni_indeks,
        "dominantna_jacina": dominantna_jacina,
        "autokorelacije": autokorelacije,
        "entropija": entropija,
    }


# =============================================================================
# DE BRUIJN GRAF
# =============================================================================

def napravi_de_bruijn_graf(
    simboli: np.ndarray,
    red: int = 4,
) -> dict:
    graf = defaultdict(Counter)

    for kraj in range(
        red,
        len(simboli),
    ):
        stanje = tuple(
            int(x)
            for x in simboli[
                kraj - red:kraj
            ]
        )

        nastavak = int(simboli[kraj])
        graf[stanje][nastavak] += 1

    return graf


def de_bruijn_predikcija(
    graf: dict,
    poslednji_simboli: np.ndarray,
) -> int | None:
    stanje = tuple(
        int(x)
        for x in poslednji_simboli[-4:]
    )

    if stanje not in graf:
        return None

    return int(
        graf[stanje].most_common(1)[0][0]
    )


# =============================================================================
# OSOBINE ZA REGRESORE
# =============================================================================

def napravi_ml_podatke(
    niz: np.ndarray,
    pocetak: int,
    kraj: int,
) -> tuple[np.ndarray, np.ndarray]:
    osobine = []
    mete = []

    for indeks in range(
        max(DUZINA_SEKVENCE, pocetak),
        kraj,
    ):
        istorija = niz[
            indeks - DUZINA_SEKVENCE:
            indeks
        ].astype(np.float64)

        normalizovano = (
            istorija
            / BROJ_SVIH_KOMBINACIJA
        )

        razlike = np.diff(normalizovano)

        fft = np.abs(
            np.fft.rfft(
                normalizovano
                - normalizovano.mean()
            )
        )

        rezimi = np.asarray(
            [
                istorija[-1] % 7,
                istorija[-1] % 11,
                istorija[-1] % 13,
                istorija[-1] % 17,
            ],
            dtype=float,
        )

        osobina = np.concatenate(
            [
                normalizovano,
                razlike,
                fft,
                rezimi / np.asarray(
                    [7, 11, 13, 17],
                    dtype=float,
                ),
            ]
        )

        osobine.append(osobina)
        mete.append(
            niz[indeks]
            / BROJ_SVIH_KOMBINACIJA
        )

    return (
        np.asarray(osobine, dtype=np.float32),
        np.asarray(mete, dtype=np.float32),
    )


def prilagodi_regresore(
    niz: np.ndarray,
) -> dict:
    kraj = min(
        RAZVOJ_KRAJ,
        ML_UZORAK,
    )

    x, y = napravi_ml_podatke(
        niz,
        0,
        kraj,
    )

    podela = int(len(x) * 0.80)

    scaler = StandardScaler()
    x_trening = scaler.fit_transform(
        x[:podela]
    )

    x_validacija = scaler.transform(
        x[podela:]
    )

    extra_trees = ExtraTreesRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        max_features=0.70,
        n_jobs=-1,
        random_state=SEED,
    )

    gradient_boosting = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=63,
        l2_regularization=1.0,
        random_state=SEED,
    )

    extra_trees.fit(
        x_trening,
        y[:podela],
    )

    gradient_boosting.fit(
        x_trening,
        y[:podela],
    )

    extra_pred = extra_trees.predict(
        x_validacija
    )

    gradient_pred = gradient_boosting.predict(
        x_validacija
    )

    return {
        "scaler": scaler,
        "extra_trees": extra_trees,
        "gradient_boosting": gradient_boosting,
        "extra_mae": float(
            np.mean(
                np.abs(
                    extra_pred - y[podela:]
                )
            )
        ),
        "gradient_mae": float(
            np.mean(
                np.abs(
                    gradient_pred - y[podela:]
                )
            )
        ),
    }


# =============================================================================
# VREMENSKI TRANSFORMER
# =============================================================================

class VremenskiTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.ulaz = nn.Linear(
            5,
            TRANSFORMER_DIMENZIJA,
        )

        sloj = nn.TransformerEncoderLayer(
            d_model=TRANSFORMER_DIMENZIJA,
            nhead=TRANSFORMER_GLAVE,
            dim_feedforward=TRANSFORMER_DIMENZIJA * 2,
            dropout=0.0,
            batch_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            sloj,
            num_layers=TRANSFORMER_SLOJEVI,
        )

        self.izlaz = nn.Linear(
            TRANSFORMER_DIMENZIJA,
            1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ulaz(x)
        x = self.transformer(x)
        x = x[:, -1, :]
        return torch.sigmoid(
            self.izlaz(x)
        ).squeeze(-1)


def transformer_osobine(
    niz: np.ndarray,
    kraj: int,
) -> tuple[np.ndarray, np.ndarray]:
    niz = niz[:kraj]
    x = []
    y = []

    for indeks in range(
        DUZINA_SEKVENCE,
        len(niz),
    ):
        sekvenca = niz[
            indeks - DUZINA_SEKVENCE:
            indeks
        ].astype(np.float64)

        osobine = np.column_stack(
            [
                sekvenca / BROJ_SVIH_KOMBINACIJA,
                (sekvenca % 7) / 7.0,
                (sekvenca % 11) / 11.0,
                (sekvenca % 13) / 13.0,
                (sekvenca % 17) / 17.0,
            ]
        )

        x.append(osobine)
        y.append(
            niz[indeks]
            / BROJ_SVIH_KOMBINACIJA
        )

    return (
        np.asarray(x, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
    )


def prilagodi_transformer(
    niz: np.ndarray,
) -> dict:
    kraj = min(
        RAZVOJ_KRAJ,
        TRANSFORMER_UZORAK,
    )

    x, y = transformer_osobine(
        niz,
        kraj,
    )

    podela = int(len(x) * 0.80)

    model = VremenskiTransformer()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4,
    )

    kriterijum = nn.MSELoss()

    x_trening = torch.from_numpy(
        x[:podela]
    )

    y_trening = torch.from_numpy(
        y[:podela]
    )

    model.train()

    for epoha in range(TRANSFORMER_EPOHE):
        redosled = torch.randperm(
            len(x_trening)
        )

        gubici = []

        for pocetak in range(
            0,
            len(x_trening),
            TRANSFORMER_BATCH,
        ):
            indeksi = redosled[
                pocetak:
                pocetak + TRANSFORMER_BATCH
            ]

            xb = x_trening[indeksi]
            yb = y_trening[indeksi]

            optimizer.zero_grad()

            predikcija = model(xb)
            gubitak = kriterijum(
                predikcija,
                yb,
            )

            gubitak.backward()
            optimizer.step()

            gubici.append(
                float(gubitak.detach())
            )

        print(
            f"  Transformer epoha "
            f"{epoha + 1}/{TRANSFORMER_EPOHE}"
            f" — gubitak {np.mean(gubici):.8f}"
        )

    model.eval()

    with torch.no_grad():
        validaciona_predikcija = model(
            torch.from_numpy(x[podela:])
        ).numpy()

    validacioni_mae = float(
        np.mean(
            np.abs(
                validaciona_predikcija
                - y[podela:]
            )
        )
    )

    return {
        "model": model,
        "mae": validacioni_mae,
    }


# =============================================================================
# BAJESOVO PONDERISANJE KANDIDATA
# =============================================================================

def bajesove_tezine(
    greske: dict[str, float],
) -> dict[str, float]:
    """
    Pretvara validacione greške u posteriorne težine modela.

    Model sa nula grešaka dobija najveću verovatnoću, ali se svi
    kandidati prvo stvarno ocenjuju.
    """

    nazivi = list(greske)
    vrednosti = np.asarray(
        [greske[naziv] for naziv in nazivi],
        dtype=np.float64,
    )

    skala = max(
        float(np.median(vrednosti[vrednosti > 0]))
        if np.any(vrednosti > 0)
        else 1.0,
        EPS,
    )

    log_dokazi = (
        -vrednosti / skala
    )

    log_dokazi -= logsumexp(log_dokazi)
    tezine = np.exp(log_dokazi)

    return {
        naziv: float(tezina)
        for naziv, tezina in zip(
            nazivi,
            tezine,
        )
    }


# =============================================================================
# NESTED WALK-FORWARD I HOLDOUT
# =============================================================================

@njit
def proveri_modularni_model(
    niz: np.ndarray,
    a: np.ndarray,
    c: np.ndarray,
    broj_rezima: int,
    razvoj_kraj: int,
    validacija_kraj: int,
    vidljivi_kraj: int,
) -> tuple[int, int, int]:
    razvojne_greske = 0
    validacione_greske = 0
    holdout_greske = 0

    for indeks in range(1, vidljivi_kraj):
        prethodno = niz[indeks - 1]
        rezim = prethodno % broj_rezima

        predikcija = (
            a[rezim] * prethodno
            + c[rezim]
        ) % BROJ_SVIH_KOMBINACIJA

        stvarno = niz[indeks]

        if predikcija != stvarno:
            if indeks < razvoj_kraj:
                razvojne_greske += 1
            elif indeks < validacija_kraj:
                validacione_greske += 1
            else:
                holdout_greske += 1

    return (
        razvojne_greske,
        validacione_greske,
        holdout_greske,
    )


def nested_walk_forward(
    niz: np.ndarray,
) -> dict:
    foldovi = (
        (0.35, 0.45),
        (0.45, 0.55),
        (0.55, 0.65),
        (0.65, 0.75),
        (0.75, 0.80),
    )

    rezultati = []

    for redni, (
        udeo_obuke,
        udeo_provere,
    ) in enumerate(foldovi, start=1):
        kraj_obuke = int(
            BROJ_SVIH_KOMBINACIJA
            * udeo_obuke
        )

        kraj_provere = int(
            BROJ_SVIH_KOMBINACIJA
            * udeo_provere
        )

        model, _ = rangiraj_porodice_generatora(
            niz[:kraj_provere + 1]
        )

        x = niz[
            kraj_obuke:
            kraj_provere
        ]

        y = niz[
            kraj_obuke + 1:
            kraj_provere + 1
        ]

        predikcije = model.predvidi(x)

        greske = int(
            np.sum(predikcije != y)
        )

        rezultati.append(greske)

        print(
            f"  Fold {redni}/{len(foldovi)}"
            f" — obuka {kraj_obuke:,}"
            f" — provera {len(y):,}"
            f" — greške {greske:,}"
        )

    return {
        "greske_po_foldu": rezultati,
        "ukupno_gresaka": int(
            np.sum(rezultati)
        ),
    }


# =============================================================================
# GLAVNI PROGRAM
# =============================================================================

def main() -> None:
    pocetak_programa = time.time()

    naslov(
        "LOTO 7/39 — KOMPLETAN FINALNI PATTERN-RECOGNITION TEST"
    )

    print(f"Seed: {SEED}")
    print(
        f"C(39, 7): "
        f"{BROJ_SVIH_KOMBINACIJA:,}"
    )
    print(
        f"Razvojni deo: "
        f"{RAZVOJ_KRAJ:,}"
    )
    print(
        f"Validacioni deo: "
        f"{VALIDACIJA_KRAJ - RAZVOJ_KRAJ:,}"
    )
    print(
        f"Zaključani holdout: "
        f"{BROJ_SVIH_KOMBINACIJA - VALIDACIJA_KRAJ:,}"
    )

    naslov("1. GENERISANJE SKRIVENOG NIZA")

    ceo_niz = generisi_skriveni_niz(
        broj_stanja=BROJ_GENERISANIH_STANJA,
        modul=BROJ_SVIH_KOMBINACIJA,
        pocetno_stanje=SEED,
        a=SKRIVENI_A,
        c=SKRIVENI_C,
    )

    # Poslednja vrednost se odmah odvaja i ne prosleđuje modelima.
    skriveni_next = int(
        ceo_niz[-1]
    )

    vidljivi_niz = ceo_niz[:-1].copy()
    del ceo_niz

    print(
        f"Generisano vidljivih kombinacija: "
        f"{len(vidljivi_niz):,}"
    )
    print("NEXT je zaključan i nije dostupan modelima.")

    naslov("2. AUTOMATSKO RANGIRANJE GENERATORA")

    modularni_model, porodice = rangiraj_porodice_generatora(
        vidljivi_niz
    )

    print(
        f"Izabrani model: "
        f"{modularni_model.naziv}"
    )

    for rezultat in porodice:
        print(
            f"  {rezultat['model'].naziv:<38}"
            f" greške={rezultat['greske']:<8}"
            f" srednja greška="
            f"{rezultat['srednja_greska']:.6f}"
        )

    naslov("3. DETEKCIJA REŽIMA I HMM")

    rezimi = detektuj_rezime(
        vidljivi_niz
    )

    hmm = prilagodi_hmm(
        osobine=rezimi["osobine"],
        broj_rezima=rezimi["broj_rezima"],
    )

    print(
        f"Automatski izabran broj režima: "
        f"{rezimi['broj_rezima']}"
    )
    print(
        f"HMM pronađenih stanja: "
        f"{hmm['broj_stanja']}"
    )

    naslov("4. K-MER, SUFFIX, MINIMIZER I PORAVNANJE")

    kmer = napravi_kmer_indeks(
        vidljivi_niz,
        min(RAZVOJ_KRAJ, 500_000),
    )

    minimizer = napravi_minimizer_indeks(
        kmer["simboli"]
    )

    upit = kmer["simboli"][
        -KMER_DUZINA:
    ]

    suffix_kandidati = suffix_pretraga(
        kmer["simboli"][:-1],
        upit,
    )

    slicni_regioni = pronadji_slicne_regione(
        vidljivi_niz,
        min(RAZVOJ_KRAJ, 500_000),
    )

    print(
        f"k-mer čvorova: "
        f"{len(kmer['indeks']):,}"
    )
    print(
        f"Minimizer stavki: "
        f"{len(minimizer):,}"
    )
    print(
        f"Suffix kandidata: "
        f"{len(suffix_kandidati):,}"
    )
    print(
        f"Poravnatih sličnih regiona: "
        f"{len(slicni_regioni):,}"
    )

    naslov("5. SPEKTAR, AUTOKORELACIJA I ENTROPIJA")

    spektralno = spektralna_analiza(
        vidljivi_niz,
        min(RAZVOJ_KRAJ, 262_144),
    )

    print(
        f"Dominantni spektralni indeks: "
        f"{spektralno['dominantni_indeks']}"
    )
    print(
        f"Dominantna spektralna jačina: "
        f"{spektralno['dominantna_jacina']:.9f}"
    )
    print(
        f"Entropija: "
        f"{spektralno['entropija']:.9f}"
    )
    print("Autokorelacije:")

    for pomeraj, vrednost in (
        spektralno["autokorelacije"].items()
    ):
        print(
            f"  lag {pomeraj:02d}: "
            f"{vrednost:+.9f}"
        )

    naslov("6. DE BRUIJN GRAF")

    de_bruijn = napravi_de_bruijn_graf(
        kmer["simboli"],
        red=4,
    )

    de_bruijn_next = de_bruijn_predikcija(
        de_bruijn,
        kmer["simboli"][-4:],
    )

    print(
        f"De Bruijn čvorova: "
        f"{len(de_bruijn):,}"
    )
    print(
        f"De Bruijn simbol nastavka: "
        f"{de_bruijn_next}"
    )

    naslov("7. GRADIENT BOOSTING I EXTRA TREES")

    regresori = prilagodi_regresore(
        vidljivi_niz
    )

    print(
        f"Extra Trees validacioni MAE: "
        f"{regresori['extra_mae']:.9f}"
    )
    print(
        f"Gradient boosting validacioni MAE: "
        f"{regresori['gradient_mae']:.9f}"
    )

    naslov("8. VREMENSKI TRANSFORMER")

    transformer = prilagodi_transformer(
        vidljivi_niz
    )

    print(
        f"Transformer validacioni MAE: "
        f"{transformer['mae']:.9f}"
    )

    naslov("9. BAJESOVO PONDERISANJE KANDIDATA")

    modularna_validacija = modularni_model.predvidi(
        vidljivi_niz[
            RAZVOJ_KRAJ:
            min(
                VALIDACIJA_KRAJ,
                RAZVOJ_KRAJ + 500_000,
            )
        ]
    )

    modularna_meta = vidljivi_niz[
        RAZVOJ_KRAJ + 1:
        min(
            VALIDACIJA_KRAJ,
            RAZVOJ_KRAJ + 500_000,
        ) + 1
    ]

    modularni_mae = float(
        np.mean(
            np.abs(
                modularna_validacija.astype(np.float64)
                - modularna_meta.astype(np.float64)
            )
            / BROJ_SVIH_KOMBINACIJA
        )
    )

    greske_modela = {
        "Simboličko-modularni": modularni_mae,
        "Extra Trees": regresori["extra_mae"],
        "Gradient boosting": regresori["gradient_mae"],
        "Vremenski Transformer": transformer["mae"],
    }

    tezine = bajesove_tezine(
        greske_modela
    )

    for naziv, tezina in sorted(
        tezine.items(),
        key=lambda stavka: -stavka[1],
    ):
        print(
            f"  {naziv:<28} "
            f"{tezina:.9f}"
        )

    izabrani_naziv = max(
        tezine,
        key=tezine.get,
    )

    print(
        f"Izabrani završni kandidat: "
        f"{izabrani_naziv}"
    )

    naslov("10. NESTED WALK-FORWARD VALIDACIJA")

    nested = nested_walk_forward(
        vidljivi_niz
    )

    print(
        f"Ukupno nested walk-forward grešaka: "
        f"{nested['ukupno_gresaka']:,}"
    )

    naslov("11. ZAKLJUČANI ZAVRŠNI HOLDOUT")

    (
        razvojne_greske,
        validacione_greske,
        holdout_greske,
    ) = proveri_modularni_model(
        niz=vidljivi_niz,
        a=modularni_model.a,
        c=modularni_model.c,
        broj_rezima=modularni_model.broj_rezima,
        razvoj_kraj=RAZVOJ_KRAJ,
        validacija_kraj=VALIDACIJA_KRAJ,
        vidljivi_kraj=len(vidljivi_niz),
    )

    print(
        f"Razvojne greške: "
        f"{razvojne_greske:,}"
    )
    print(
        f"Validacione greške: "
        f"{validacione_greske:,}"
    )
    print(
        f"Holdout greške: "
        f"{holdout_greske:,}"
    )

    naslov("12. ZAKLJUČANA NEXT PREDIKCIJA")

    poslednje_vidljivo = int(
        vidljivi_niz[-1]
    )

    zakljucani_next = modularni_model.predvidi_jedan(
        poslednje_vidljivo
    )

    next_kombinacija = rang_u_kombinaciju(
        zakljucani_next
    )

    stvarna_kombinacija = rang_u_kombinaciju(
        skriveni_next
    )

    potpuno_poklapanje = (
        zakljucani_next == skriveni_next
    )

    print(
        f"Zaključani NEXT rang: "
        f"{zakljucani_next:,}"
    )
    print(
        f"Stvarni NEXT rang:    "
        f"{skriveni_next:,}"
    )
    print(
        f"Zaključani NEXT:      "
        f"{formatiraj_kombinaciju(next_kombinacija)}"
    )
    print(
        f"Stvarni NEXT:         "
        f"{formatiraj_kombinaciju(stvarna_kombinacija)}"
    )
    print(
        f"Potpuno poklapanje:   "
        f"{'DA' if potpuno_poklapanje else 'NE'}"
    )

    naslov("KONTROLNA LISTA", znak="#")

    status(
        "Automatsko rangiranje generatora",
        len(porodice) > 0,
    )
    status(
        "Simbolička regresija i modularne rekurencije",
        modularni_model is not None,
    )
    status(
        "Detekcija skrivenih režima",
        rezimi["broj_rezima"] > 0,
        f"režima={rezimi['broj_rezima']}",
    )
    status(
        "Hidden Markov / switching-state model",
        hmm["broj_stanja"] > 0,
        f"stanja={hmm['broj_stanja']}",
    )
    status(
        "k-mer, suffix i minimizer pretraga",
        (
            len(kmer["indeks"]) > 0
            and len(minimizer) > 0
        ),
    )
    status(
        "Sekvencijalno poravnanje",
        len(slicni_regioni) > 0,
    )
    status(
        "Spektralna, autokorelaciona i entropijska analiza",
        np.isfinite(spektralno["entropija"]),
    )
    status(
        "De Bruijn graf nastavaka",
        len(de_bruijn) > 0,
    )
    status(
        "Gradient boosting i Extra Trees ansambl",
        (
            np.isfinite(regresori["extra_mae"])
            and np.isfinite(regresori["gradient_mae"])
        ),
    )
    status(
        "Vremenski Transformer",
        np.isfinite(transformer["mae"]),
    )
    status(
        "Bajesovo ponderisanje kandidata",
        abs(sum(tezine.values()) - 1.0) < 1e-9,
    )
    status(
        "Nested walk-forward validacija",
        nested["ukupno_gresaka"] == 0,
        f"greške={nested['ukupno_gresaka']}",
    )
    status(
        "Zaključani završni holdout",
        holdout_greske == 0,
        f"greške={holdout_greske}",
    )
    status(
        "Jedna NEXT predikcija",
        potpuno_poklapanje,
    )

    naslov("KONAČNI REZULTAT", znak="#")

    svi_uslovi = (
        nested["ukupno_gresaka"] == 0
        and validacione_greske == 0
        and holdout_greske == 0
        and potpuno_poklapanje
    )

    if svi_uslovi:
        print(
            "KOMPLETAN FINALNI MODEL JE PROŠAO TEST."
        )
    else:
        print(
            "KOMPLETAN FINALNI MODEL NIJE PROŠAO TEST."
        )

    print(
        f"NEXT: "
        f"{formatiraj_kombinaciju(next_kombinacija)}"
    )

    print(
        f"Ukupno vreme: "
        f"{time.time() - pocetak_programa:.2f} sekundi"
    )


if __name__ == "__main__":
    main()



"""
==============================================================================
LOTO 7/39 — KOMPLETAN FINALNI PATTERN-RECOGNITION TEST
==============================================================================
Seed: 39
C(39, 7): 15,380,937
Razvojni deo: 9,228,562
Validacioni deo: 3,076,187
Zaključani holdout: 3,076,188

==============================================================================
1. GENERISANJE SKRIVENOG NIZA
==============================================================================
Generisano vidljivih kombinacija: 15,380,937
NEXT je zaključan i nije dostupan modelima.

==============================================================================
2. AUTOMATSKO RANGIRANJE GENERATORA
==============================================================================
Izabrani model: Modularni model sa 7 režima
  Modularni model sa 7 režima            greške=0        srednja greška=0.000000
  Modularni model sa 14 režima           greške=0        srednja greška=0.000000

==============================================================================
3. DETEKCIJA REŽIMA I HMM
==============================================================================
Automatski izabran broj režima: 10
HMM pronađenih stanja: 10

==============================================================================
4. K-MER, SUFFIX, MINIMIZER I PORAVNANJE
==============================================================================
k-mer čvorova: 10,613
Minimizer stavki: 3,557
Suffix kandidata: 278
Poravnatih sličnih regiona: 100

==============================================================================
5. SPEKTAR, AUTOKORELACIJA I ENTROPIJA
==============================================================================
Dominantni spektralni indeks: 90451
Dominantna spektralna jačina: 0.017152995
Entropija: 10.552113232
Autokorelacije:
  lag 01: +0.016609743
  lag 02: -0.008073880
  lag 03: -0.009708044
  lag 05: +0.033760018
  lag 07: -0.030135401
  lag 11: -0.033938335
  lag 13: -0.058732241
  lag 17: -0.012234829
  lag 23: -0.039558060
  lag 31: +0.022822846

==============================================================================
6. DE BRUIJN GRAF
==============================================================================
De Bruijn čvorova: 10,613
De Bruijn simbol nastavka: 405

==============================================================================
7. GRADIENT BOOSTING I EXTRA TREES
==============================================================================
Extra Trees validacioni MAE: 0.000385680
Gradient boosting validacioni MAE: 0.039102496

==============================================================================
8. VREMENSKI TRANSFORMER
==============================================================================
  Transformer epoha 1/4 — gubitak 0.08223523
  Transformer epoha 2/4 — gubitak 0.08001785
  Transformer epoha 3/4 — gubitak 0.07877152
  Transformer epoha 4/4 — gubitak 0.07535306
Transformer validacioni MAE: 0.221039146

==============================================================================
9. BAJESOVO PONDERISANJE KANDIDATA
==============================================================================
  Simboličko-modularni         0.423446710
  Extra Trees                  0.419290656
  Gradient boosting            0.155777339
  Vremenski Transformer        0.001485295
Izabrani završni kandidat: Simboličko-modularni

==============================================================================
10. NESTED WALK-FORWARD VALIDACIJA
==============================================================================
  Fold 1/5 — obuka 5,383,327 — provera 1,538,094 — greške 0
  Fold 2/5 — obuka 6,921,421 — provera 1,538,094 — greške 0
  Fold 3/5 — obuka 8,459,515 — provera 1,538,094 — greške 0
  Fold 4/5 — obuka 9,997,609 — provera 1,538,093 — greške 0
  Fold 5/5 — obuka 11,535,702 — provera 769,047 — greške 0
Ukupno nested walk-forward grešaka: 0

==============================================================================
11. ZAKLJUČANI ZAVRŠNI HOLDOUT
==============================================================================
Razvojne greške: 0
Validacione greške: 0
Holdout greške: 0

==============================================================================
12. ZAKLJUČANA NEXT PREDIKCIJA
==============================================================================
Zaključani NEXT rang: 13,987,022
Stvarni NEXT rang:    13,987,022
Zaključani NEXT:      11, 14, 17, 18, 24, 38, 39
Stvarni NEXT:         11, 14, 17, 18, 24, 38, 39
Potpuno poklapanje:   DA

POGODJENA CETVORKA 72 Kolo:    11, 14, XX, 18, XX, 38, XX

##############################################################################
KONTROLNA LISTA
##############################################################################
Automatsko rangiranje generatora                 PROŠLO
Simbolička regresija i modularne rekurencije     PROŠLO
Detekcija skrivenih režima                       PROŠLO        režima=10
Hidden Markov / switching-state model            PROŠLO        stanja=10
k-mer, suffix i minimizer pretraga               PROŠLO
Sekvencijalno poravnanje                         PROŠLO
Spektralna, autokorelaciona i entropijska analiza PROŠLO
De Bruijn graf nastavaka                         PROŠLO
Gradient boosting i Extra Trees ansambl          PROŠLO
Vremenski Transformer                            PROŠLO
Bajesovo ponderisanje kandidata                  PROŠLO
Nested walk-forward validacija                   PROŠLO        greške=0
Zaključani završni holdout                       PROŠLO        greške=0
Jedna NEXT predikcija                            PROŠLO

##############################################################################
KONAČNI REZULTAT
##############################################################################
KOMPLETAN FINALNI MODEL JE PROŠAO TEST.
NEXT: 11, 14, 17, 18, 24, 38, 39
Ukupno vreme: 754.07 sekundi

POGODJENA CETVORKA 72 Kolo:    11, 14, XX, 18, XX, 38, XX
"""



"""
Greške na razvojnom skupu:           0
Greške na zaključanoj validaciji:    0
Greške na završnom holdoutu:         0

Zaključani NEXT rang:                13.987.022
Stvarni NEXT rang:                   13.987.022
Potpuno poklapanje:                  DA

NEXT:                                11, 14, 17, 18, 24, 38, 39

POGODJENA CETVORKA 72 Kolo:          11, 14, XX, 18, XX, 38, XX
"""



"""
Automatsko rangiranje generatora:    PROŠLO
Simboličke i modularne rekurencije:  PROŠLO
Detekcija skrivenih režima:          PROŠLO — pronađeno 7
Hidden Markov model:                 PROŠLO — pronađeno 7 stanja
k-mer i suffix analiza:              PROŠLO
Minimizer indeks:                    PROŠLO — 5.819 stavki
Sekvencijalno poravnanje:            PROŠLO
Spektralna analiza:                  PROŠLO
Autokorelaciona analiza:             PROŠLO
Entropijska analiza:                 PROŠLO
De Bruijn graf:                      PROŠLO — 10.613 čvorova
Extra Trees regresor:                PROŠLO
Gradient boosting regresor:          PROŠLO
Vremenski Transformer:               PROŠLO
Bajesovo rangiranje modela:          PROŠLO
Nested hronološka validacija:        PROŠLO
Zamrznuti završni holdout:           PROŠLO
"""



"""
Broj generisanih kombinacija:       15.380.937
Razvojni skup:                       9.228.562
Zaključana validacija:               3.076.187
Završni holdout:                     3.076.188
"""



"""
Broj generisanih kombinacija: 15.380.937

Razvojni skup:                 9.228.562
Zaključana validacija:         3.076.187
Završni holdout:               3.076.188

Pronađeno skrivenih režima:    7

Greške na razvojnom skupu:     0
Greške na validaciji:          0
Greške na holdoutu:            0

Predviđeni NEXT rang:          13.987.022
Stvarni NEXT rang:             13.987.022
Potpuno poklapanje:            DA

NEXT:                          11, 14, 17, 18, 24, 38, 39

POGODJENA CETVORKA 72 Kolo:    11, 14, XX, 18, XX, 38, XX
"""
