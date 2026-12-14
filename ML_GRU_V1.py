# ML_GRU 
# GRU - Gated Recurrent Unit 



# ======================================================================
# ML_GRU_V1.py
# ======================================================================
#
# Deep Learning
#
# Gated Recurrent Unit
# Full Historical Recurrent State
# Backpropagation Through Time
# Dynamic Pairwise Potentials
# Structured Seven-Number Likelihood
# Exact Forward Normalization
# Exact Viterbi MAP
#
# Loto 7/39
#
# Python 3.11.13
# Apple M1 Pro | 16 GB RAM
#
# ======================================================================
#
# OSNOVNA IDEJA
#
# Svako poznato loto kolo ulazi u GRU neuronsku mrezu.
#
# GRU odrzava skriveno stanje koje prenosi informacije
# kroz kompletnu hronolosku istoriju.
#
# Update gate odredjuje koliko prethodnog stanja ostaje.
#
# Reset gate odredjuje koji deo prethodnog stanja
# ucestvuje u formiranju novog kandidata.
#
# Skriveno stanje neposredno odredjuje:
#
# 1. Dinamicke potencijale pojedinacnih brojeva.
# 2. Dinamicke potencijale veza izmedju brojeva.
#
# Sedmorka se predstavlja kao strogo rastuci niz:
#
# x1 < x2 < x3 < x4 < x5 < x6 < x7
#
# Time svaki neuredjeni skup ima jednu reprezentaciju.
#
# Ne koristim osam razmaka.
#
# Model uci zajednicku raspodelu sedam razlicitih brojeva.
#
# Normalizacija se racuna tacnim Forward algoritmom.
#
# Gradijenti prolaze kroz normalizaciju i celu GRU istoriju.
#
# NEXT se dobija egzaktnim Viterbi dekoderom.
#
# ======================================================================

import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import random
import re
import math

from pathlib import Path
from itertools import combinations
from dataclasses import dataclass

import numpy as np

try:

    import torch
    import torch.nn as nn

except ImportError as error:

    raise ImportError(
        "Nedostaje PyTorch. "
        "Instalacija: python3 -m pip install torch"
    ) from error


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)

torch.manual_seed(39)

torch.set_num_threads(4)

torch.use_deterministic_algorithms(True)


# ======================================================================
# CSV FAJLOVI
# ======================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

TOTAL_COMBINATIONS = math.comb(
    N,
    K
)

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

MAX_CONSECUTIVE = 4

DEVICE = torch.device("cpu")

MODEL_DTYPE = torch.float32

DETAILS = False

EPS = 1.0e-14


# ======================================================================
# ARHITEKTURA
#
# Svako kolo ima cetiri kanala od po 39 vrednosti.
#
# 1. Trenutno poznato kolo.
# 2. Promena prema prethodnom kolu.
# 3. Vreme od poslednjeg pojavljivanja.
# 4. Promena vremenske aktivnosti.
#
# GRU obradjuje sve kanale hronoloski.
# ======================================================================

INPUT_CHANNELS = 4

INPUT_SIZE = N * INPUT_CHANNELS

INTERACTION_RANK = 4

NODE_LIMIT = 1.50

EDGE_LIMIT = 1.00

LEARNING_RATE = 0.008

GRADIENT_CLIP = 1.0

WEIGHT_DECAY = 0.0005


# ======================================================================
# PARAMETRI HRONOLOSKE VALIDACIJE
# ======================================================================

HIDDEN_SIZES = (
    12,
    24,
)

EPOCH_CHECKPOINTS = (
    4,
    10,
    20,
)

PREDICTION_SCALES = (
    0.10,
    0.25,
    0.50,
    1.00,
)


@dataclass(frozen=True)
class Parameters:

    hidden_size: int
    epochs: int
    scale: float


# ======================================================================
# STRUKTURE PODATAKA
# ======================================================================

@dataclass
class Dataset:

    draws: np.ndarray

    inputs: torch.Tensor
    targets: torch.Tensor


@dataclass
class Distribution:

    nodes: np.ndarray
    edges: np.ndarray

    log_partition: float


@dataclass
class ModelResult:

    path: Path
    draws: np.ndarray

    parameters: Parameters

    validation: float
    test: float

    next_numbers: tuple
    next_probability: float

    nodes: np.ndarray
    edges: np.ndarray

    hidden_state: np.ndarray
    log_partition: float


# ======================================================================
# UCITAVANJE CSV FAJLOVA
# ======================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV fajl ne postoji: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            fields = re.split(
                r"[,;\s]+",
                line
            )

            if len(fields) != K:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Ocekivano je sedam brojeva."
                )

            try:

                numbers = tuple(
                    int(value)
                    for value in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Neispravna vrednost."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Duplirani brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Broj van intervala 1-39."
                )

            rows.append(
                sorted(numbers)
            )

    draws = np.asarray(
        rows,
        dtype=np.int64
    )

    if len(draws) < 300:

        raise ValueError(
            f"{path.name} | Nedovoljno istorijskih kola."
        )

    return draws - 1


# ======================================================================
# BINARNA REPREZENTACIJA KOLA
#
# Sedam brojeva predstavlja jedan neuredjeni skup.
#
# Poredak brojeva unutar CSV reda nema uticaj.
# ======================================================================

def membership_matrix(draws):

    membership = np.zeros(
        (len(draws), N),
        dtype=np.float64
    )

    membership[
        np.arange(len(draws))[:, None],
        draws
    ] = 1.0

    if not np.all(
        membership.sum(axis=1) == K
    ):

        raise RuntimeError(
            "Neispravna reprezentacija loto kola."
        )

    return membership


# ======================================================================
# HRONOLOSKI ULAZNI KANALI
#
# Ulaz indeksa t koristi samo kola 0,...,t.
#
# Cilj tog ulaza je kolo t+1.
#
# Poslednji ulaz nema poznati cilj.
# On je namenjen za NEXT.
#
# Nema globalne standardizacije koja bi koristila
# buduce istorijske rezultate.
# ======================================================================

def prepare_inputs(draws):

    membership = membership_matrix(
        draws
    )

    n = len(draws)

    features = np.empty(
        (n, INPUT_SIZE),
        dtype=np.float32
    )

    last_seen = np.full(
        N,
        -1,
        dtype=np.int64
    )

    previous = np.zeros(
        N,
        dtype=np.float64
    )

    fast_activity = np.zeros(
        N,
        dtype=np.float64
    )

    slow_activity = np.zeros(
        N,
        dtype=np.float64
    )

    fast_mass = 0.0
    slow_mass = 0.0

    fast_decay = math.exp(
        -1.0 / 12.0
    )

    slow_decay = math.exp(
        -1.0 / 96.0
    )

    for index in range(n):

        current = membership[index]

        active = np.flatnonzero(
            current > 0.0
        )

        # ----------------------------------------------------------
        # Kanal 1
        #
        # Trenutno poznato kolo.
        # ----------------------------------------------------------

        channel_1 = current.copy()

        # ----------------------------------------------------------
        # Kanal 2
        #
        # Promena prisustva brojeva.
        # ----------------------------------------------------------

        if index == 0:

            channel_2 = np.zeros(
                N,
                dtype=np.float64
            )

        else:

            channel_2 = (
                current - previous
            )

        # ----------------------------------------------------------
        # Kanal 3
        #
        # Starost poslednjeg poznatog pojavljivanja.
        # ----------------------------------------------------------

        last_seen[active] = index

        age = np.where(
            last_seen >= 0,
            index - last_seen,
            index + 1
        ).astype(np.float64)

        channel_3 = (
            np.log1p(age)
            / math.log(40.0)
        )

        # ----------------------------------------------------------
        # Kanal 4
        #
        # Razlika kratkorocne i dugorocne aktivnosti.
        # ----------------------------------------------------------

        fast_activity = (
            fast_decay * fast_activity
            + current
        )

        slow_activity = (
            slow_decay * slow_activity
            + current
        )

        fast_mass = (
            fast_decay * fast_mass
            + 1.0
        )

        slow_mass = (
            slow_decay * slow_mass
            + 1.0
        )

        channel_4 = (
            fast_activity / fast_mass
            - slow_activity / slow_mass
        )

        features[index] = np.concatenate(
            (
                channel_1,
                channel_2,
                channel_3,
                channel_4
            )
        ).astype(np.float32)

        previous = current.copy()

    if not np.all(
        np.isfinite(features)
    ):

        raise RuntimeError(
            "Neispravne GRU ulazne karakteristike."
        )

    return features


def prepare_dataset(draws):

    features = prepare_inputs(
        draws
    )

    inputs = torch.as_tensor(
        features,
        dtype=MODEL_DTYPE,
        device=DEVICE
    )

    targets = torch.as_tensor(
        draws[1:],
        dtype=torch.long,
        device=DEVICE
    )

    if len(inputs) != len(targets) + 1:

        raise RuntimeError(
            "Neispravno poravnanje GRU ulaza i ciljeva."
        )

    return Dataset(
        draws=draws,
        inputs=inputs,
        targets=targets
    )


# ======================================================================
# DETERMINISTICKA INICIJALIZACIJA
#
# Ne koristim slucajne pocetne tezine u modelu.
#
# Pocetne matrice dobijam iz deterministickih
# trigonometrijskih funkcija.
#
# Sve neuronske tezine dalje se uce gradijentima.
# ======================================================================

def deterministic_matrix(
    rows,
    columns,
    phase,
    gain
):

    i = torch.arange(
        1,
        rows + 1,
        dtype=torch.float64
    )[:, None]

    j = torch.arange(
        1,
        columns + 1,
        dtype=torch.float64
    )[None, :]

    values = (
        torch.sin(
            (i + phase)
            * (j + 0.37)
            * 1.618033988749895
        )
        +
        torch.cos(
            (i + 0.73)
            * (j + phase)
            * 0.754877666246693
        )
    )

    row_norm = torch.linalg.vector_norm(
        values,
        dim=1,
        keepdim=True
    )

    values = (
        gain
        * values
        / torch.clamp(
            row_norm,
            min=1.0e-12
        )
    )

    return values.to(
        dtype=MODEL_DTYPE
    )


# ======================================================================
# GRU SA DETERMINISTICKOM INICIJALIZACIJOM
#
# Standardna PyTorch GRU celija.
#
# Reset gate:
#
# r_t = sigmoid(W_ir*x_t + W_hr*h_(t-1) + bias)
#
# Update gate:
#
# z_t = sigmoid(W_iz*x_t + W_hz*h_(t-1) + bias)
#
# Kandidat:
#
# n_t = tanh(W_in*x_t + r_t*(W_hn*h_(t-1) + bias))
#
# Skriveno stanje:
#
# h_t = (1-z_t)*n_t + z_t*h_(t-1)
# ======================================================================

class DeterministicGRU(nn.GRU):

    def reset_parameters(self):

        hidden = self.hidden_size

        with torch.no_grad():

            for name, parameter in self.named_parameters():

                if "weight_ih" in name:

                    matrix = deterministic_matrix(
                        parameter.shape[0],
                        parameter.shape[1],
                        phase=0.23,
                        gain=1.10
                    )

                    parameter.copy_(
                        matrix.to(
                            dtype=parameter.dtype,
                            device=parameter.device
                        )
                    )

                elif "weight_hh" in name:

                    for gate in range(3):

                        start = gate * hidden
                        stop = start + hidden

                        matrix = deterministic_matrix(
                            hidden,
                            hidden,
                            phase=1.31 + gate,
                            gain=1.0
                        ).to(
                            dtype=torch.float64
                        )

                        orthogonal, _ = (
                            torch.linalg.qr(
                                matrix
                            )
                        )

                        parameter[
                            start:stop
                        ].copy_(
                            (
                                0.90
                                * orthogonal
                            ).to(
                                dtype=parameter.dtype,
                                device=parameter.device
                            )
                        )

                elif "bias" in name:

                    parameter.zero_()

                    if "bias_ih" in name:

                        parameter[
                            hidden:2 * hidden
                        ].fill_(1.0)


# ======================================================================
# DETERMINISTICKI REGRESIONI SLOJ
# ======================================================================

class DeterministicLinear(nn.Module):

    def __init__(
        self,
        input_size,
        output_size,
        phase,
        gain
    ):

        super().__init__()

        matrix = deterministic_matrix(
            output_size,
            input_size,
            phase,
            gain
        )

        self.weight = nn.Parameter(
            matrix
        )

        self.bias = nn.Parameter(
            torch.zeros(
                output_size,
                dtype=MODEL_DTYPE
            )
        )

    def forward(self, values):

        return torch.nn.functional.linear(
            values,
            self.weight,
            self.bias
        )


# ======================================================================
# GRU DISTRIBUTIONAL REGRESSION
#
# Iz svakog skrivenog stanja dobijam:
#
# u_t(i):
# dinamicki potencijal broja i.
#
# q_t(i):
# naucenu reprezentaciju izvora veze.
#
# k_t(j):
# naucenu reprezentaciju odredista veze.
#
# Dinamicki potencijal veze:
#
# v_t(i,j) = tanh(q_t(i) dot k_t(j) / sqrt(rank))
#
# Veze zavise od celokupnog prethodnog GRU stanja.
#
# Broj izlaznih veza je 39 x 39.
#
# U rastucoj sedmorki aktivne su samo veze i < j.
# ======================================================================

class GRUDistributionModel(nn.Module):

    def __init__(
        self,
        hidden_size
    ):

        super().__init__()

        self.hidden_size = hidden_size

        self.gru = DeterministicGRU(
            input_size=INPUT_SIZE,
            hidden_size=hidden_size,
            num_layers=1,
            bias=True,
            batch_first=True,
            dropout=0.0,
            bidirectional=False
        )

        self.node_head = DeterministicLinear(
            hidden_size,
            N,
            phase=2.17,
            gain=0.30
        )

        self.source_head = DeterministicLinear(
            hidden_size,
            N * INTERACTION_RANK,
            phase=3.43,
            gain=0.65
        )

        self.destination_head = DeterministicLinear(
            hidden_size,
            N * INTERACTION_RANK,
            phase=5.71,
            gain=0.65
        )

        self.source_embedding = nn.Parameter(
            deterministic_matrix(
                N,
                INTERACTION_RANK,
                phase=7.13,
                gain=0.35
            )
        )

        self.destination_embedding = nn.Parameter(
            deterministic_matrix(
                N,
                INTERACTION_RANK,
                phase=9.37,
                gain=0.35
            )
        )

    def encode(
        self,
        inputs,
        initial_state=None
    ):

        if inputs.ndim != 2:

            raise ValueError(
                "GRU ocekuje sekvencu oblika T x INPUT_SIZE."
            )

        sequence = inputs.unsqueeze(
            0
        )

        hidden_sequence, final_state = self.gru(
            sequence,
            initial_state
        )

        return (
            hidden_sequence.squeeze(0),
            final_state
        )

    def decode(
        self,
        hidden_sequence
    ):

        length = len(
            hidden_sequence
        )

        raw_nodes = self.node_head(
            hidden_sequence
        )

        nodes = (
            NODE_LIMIT
            * torch.tanh(
                raw_nodes
            )
        )

        source = self.source_head(
            hidden_sequence
        ).reshape(
            length,
            N,
            INTERACTION_RANK
        )

        destination = self.destination_head(
            hidden_sequence
        ).reshape(
            length,
            N,
            INTERACTION_RANK
        )

        source = (
            source
            + self.source_embedding.unsqueeze(0)
        )

        destination = (
            destination
            + self.destination_embedding.unsqueeze(0)
        )

        source = torch.tanh(
            source
        )

        destination = torch.tanh(
            destination
        )

        interactions = torch.bmm(
            source,
            destination.transpose(
                1,
                2
            )
        )

        interactions = (
            interactions
            / math.sqrt(
                INTERACTION_RANK
            )
        )

        edges = (
            EDGE_LIMIT
            * torch.tanh(
                interactions
            )
        )

        return nodes, edges

    def forward(
        self,
        inputs
    ):

        hidden_sequence, state = self.encode(
            inputs
        )

        nodes, edges = self.decode(
            hidden_sequence
        )

        return nodes, edges, state


# ======================================================================
# ZAJEDNICKA RASPODELA SEDMORKE
#
# Za sortiranu sedmorku:
#
# x1 < x2 < x3 < x4 < x5 < x6 < x7
#
# Score(S) =
#
# suma_j u(xj)
# +
# suma_j v(xj,x_(j+1))
#
# P(S) = exp(Score(S)) / Z
#
# Z = suma svih dozvoljenih sedmorki odgovarajuce tezine.
#
# Za obuku i validaciju prostor obuhvata svih
# 15.380.937 sedmorki.
#
# Ogranicenje uzastopnih brojeva koristi se pri NEXT izboru.
# ======================================================================

@torch.no_grad()
def verify_potential_bounds(
    nodes,
    edges
):

    if not torch.isfinite(nodes).all().item():

        raise RuntimeError(
            "Neispravni GRU potencijali brojeva."
        )

    if not torch.isfinite(edges).all().item():

        raise RuntimeError(
            "Neispravni GRU potencijali veza."
        )


# ======================================================================
# EXACT FORWARD PARTITION FUNCTION
#
# F_1(j) = exp(u(j))
#
# F_k(j) =
#
# exp(u(j))
# *
# suma_{i<j} F_(k-1)(i) * exp(v(i,j))
#
# Z = suma_j F_7(j)
#
# Rekurzija koristi strogo rastuce indekse.
#
# Time automatski izbegavam ponavljanje brojeva.
#
# Sve operacije ostaju deo PyTorch gradijentnog grafa.
# ======================================================================

def log_partition_function(
    nodes,
    edges
):

    if nodes.ndim != 2:

        raise ValueError(
            "Pogresna dimenzija potencijala brojeva."
        )

    batch, n = nodes.shape

    if edges.shape != (
        batch,
        n,
        n
    ):

        raise ValueError(
            "Pogresna dimenzija potencijala veza."
        )

    if n < K:

        raise ValueError(
            "Nedovoljno brojeva za sedmorku."
        )

    # --------------------------------------------------------------
    # Stabilno centriranje.
    #
    # Svaka kombinacija sadrzi tacno sedam cvorova
    # i sest usmerenih veza.
    #
    # Zato zajednicki pomeraj ne menja raspodelu.
    # --------------------------------------------------------------

    node_shift = nodes.amax(
        dim=1,
        keepdim=True
    )

    edge_shift = edges.amax(
        dim=(1, 2),
        keepdim=True
    )

    node_weights = torch.exp(
        nodes - node_shift
    )

    edge_weights = torch.exp(
        edges - edge_shift
    )

    edge_weights = torch.triu(
        edge_weights,
        diagonal=1
    )

    forward = node_weights

    for selected in range(
        2,
        K + 1
    ):

        propagated = torch.bmm(
            forward.unsqueeze(1),
            edge_weights
        ).squeeze(1)

        forward = (
            propagated
            * node_weights
        )

    partition = forward.sum(
        dim=1
    )

    log_partition = (
        torch.log(partition)
        + K * node_shift.squeeze(1)
        + (K - 1)
        * edge_shift.reshape(-1)
    )

    return log_partition


# ======================================================================
# SKOR STVARNE SEDMORKE
# ======================================================================

def observed_scores(
    nodes,
    edges,
    targets
):

    batch = len(targets)

    row_indices = torch.arange(
        batch,
        device=targets.device
    )[:, None]

    selected_nodes = nodes.gather(
        1,
        targets
    ).sum(
        dim=1
    )

    selected_edges = edges[
        row_indices,
        targets[:, :-1],
        targets[:, 1:]
    ].sum(
        dim=1
    )

    return (
        selected_nodes
        + selected_edges
    )


# ======================================================================
# NEGATIVE LOG LIKELIHOOD
#
# NLL(S) = log Z - Score(S)
#
# Gradijent prolazi kroz:
#
# - normalizaciju sedmorke
# - interakcije brojeva
# - individualne potencijale
# - GRU gate mehanizme
# - prethodna skrivena stanja
#
# Nema klasifikacije pojedinacnih pozicija.
# ======================================================================

def structured_nll(
    nodes,
    edges,
    targets
):

    log_partition = log_partition_function(
        nodes,
        edges
    )

    scores = observed_scores(
        nodes,
        edges,
        targets
    )

    losses = (
        log_partition
        - scores
    )

    return losses.mean()


# ======================================================================
# KREIRANJE MODELA
# ======================================================================

def create_model(
    hidden_size
):

    model = GRUDistributionModel(
        hidden_size
    )

    model = model.to(
        device=DEVICE,
        dtype=MODEL_DTYPE
    )

    return model


def create_optimizer(model):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        foreach=False
    )

    return optimizer


# ======================================================================
# BACKPROPAGATION THROUGH TIME
#
# Jedna epoha obradjuje celu trening istoriju.
#
# Nema nasumicnih sekvenci.
# Nema nasumicnih mini-batcheva.
# Nema mesanja hronologije.
# Nema dropout slojeva.
#
# Skriveno stanje se prenosi kroz sve trening prelaze.
#
# Parametri se azuriraju jednom nakon izracunavanja
# gradijenata kompletne trening sekvence.
# ======================================================================

def train_epoch(
    model,
    optimizer,
    dataset,
    train_end
):

    model.train()

    optimizer.zero_grad(
        set_to_none=True
    )

    inputs = dataset.inputs[
        :train_end
    ]

    targets = dataset.targets[
        :train_end
    ]

    nodes, edges, _ = model(
        inputs
    )

    loss = structured_nll(
        nodes,
        edges,
        targets
    )

    if not torch.isfinite(
        loss
    ).item():

        raise RuntimeError(
            "GRU trening je proizveo neispravan NLL."
        )

    loss.backward()

    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=GRADIENT_CLIP
    )

    if not torch.isfinite(
        gradient_norm
    ).item():

        raise RuntimeError(
            "Neispravan GRU gradijent."
        )

    optimizer.step()

    return float(
        loss.detach().cpu().item()
    )


# ======================================================================
# TRENIRANJE IZABRANE ARHITEKTURE
# ======================================================================

def train_model(
    dataset,
    train_end,
    hidden_size,
    epochs
):

    model = create_model(
        hidden_size
    )

    optimizer = create_optimizer(
        model
    )

    for epoch in range(
        1,
        epochs + 1
    ):

        loss = train_epoch(
            model,
            optimizer,
            dataset,
            train_end
        )

        if DETAILS:

            print(
                f"EPOCH {epoch:02d} | TRAIN NLL {loss:.8f}"
            )

    model.eval()

    return model


# ======================================================================
# HRONOLOSKA EVALUACIJA
#
# Skriveno stanje se ponovo racuna od prvog poznatog kola
# koristeci trenutno zamrznute parametre.
#
# GRU je jednosmeran.
#
# Skriveno stanje indeksa t ne koristi nijedan kasniji ulaz.
#
# Za blok [start, end) merim samo odgovarajuce ciljeve.
# ======================================================================

@torch.no_grad()
def evaluation_potentials(
    model,
    dataset,
    start,
    end
):

    model.eval()

    if not 0 <= start < end <= len(dataset.targets):

        raise ValueError(
            "Neispravan evaluacioni interval."
        )

    hidden_sequence, _ = model.encode(
        dataset.inputs[:end]
    )

    hidden_block = hidden_sequence[
        start:end
    ]

    nodes, edges = model.decode(
        hidden_block
    )

    verify_potential_bounds(
        nodes,
        edges
    )

    # Evaluaciju radim u dvostrukoj preciznosti.

    return (
        nodes.to(torch.float64),
        edges.to(torch.float64),
        dataset.targets[start:end]
    )


@torch.no_grad()
def evaluate_scaled_nll(
    nodes,
    edges,
    targets,
    scale
):

    loss = structured_nll(
        nodes * scale,
        edges * scale,
        targets
    )

    value = float(
        loss.cpu().item()
    )

    if not math.isfinite(value) or value < 0.0:

        raise RuntimeError(
            "Neispravan evaluacioni NLL."
        )

    return value


# ======================================================================
# HRONOLOSKA VALIDACIJA
#
# Biram:
#
# 1. Velicinu GRU skrivenog stanja.
# 2. Broj epoha.
# 3. Intenzitet naucenih potencijala.
#
# Test skup ostaje potpuno odvojen.
# ======================================================================

def select_parameters(
    dataset,
    train_end,
    validation_end
):

    best_parameters = None
    best_loss = np.inf

    max_epochs = max(
        EPOCH_CHECKPOINTS
    )

    for hidden_size in HIDDEN_SIZES:

        model = create_model(
            hidden_size
        )

        optimizer = create_optimizer(
            model
        )

        for epoch in range(
            1,
            max_epochs + 1
        ):

            train_loss = train_epoch(
                model,
                optimizer,
                dataset,
                train_end
            )

            if epoch not in EPOCH_CHECKPOINTS:
                continue

            nodes, edges, targets = (
                evaluation_potentials(
                    model,
                    dataset,
                    train_end,
                    validation_end
                )
            )

            for scale in PREDICTION_SCALES:

                validation_loss = evaluate_scaled_nll(
                    nodes,
                    edges,
                    targets,
                    scale
                )

                if DETAILS:

                    print(
                        f"HIDDEN {hidden_size:02d} "
                        f"| EPOCH {epoch:02d} "
                        f"| SCALE {scale:.2f} "
                        f"| TRAIN {train_loss:.8f} "
                        f"| VALID {validation_loss:.8f}"
                    )

                if validation_loss < best_loss:

                    best_loss = validation_loss

                    best_parameters = Parameters(
                        hidden_size=hidden_size,
                        epochs=epoch,
                        scale=scale
                    )

            del nodes
            del edges
            del targets

        del optimizer
        del model

    if best_parameters is None:

        raise RuntimeError(
            "Nije pronadjena validna GRU arhitektura."
        )

    return (
        best_parameters,
        float(best_loss)
    )


# ======================================================================
# NEZAVISNI HRONOLOSKI TEST
#
# Parametri su zamrznuti nakon validacije.
#
# Model se ponovo obucava na treningu i validaciji.
#
# Test rezultati ne uticu na neuronske tezine.
#
# Ranija poznata test kola mogu uticati na kasnije
# skriveno stanje GRU mreze.
# ======================================================================

def evaluate_test(
    dataset,
    validation_end,
    parameters
):

    model = train_model(
        dataset,
        validation_end,
        parameters.hidden_size,
        parameters.epochs
    )

    nodes, edges, targets = evaluation_potentials(
        model,
        dataset,
        validation_end,
        len(dataset.targets)
    )

    test_loss = evaluate_scaled_nll(
        nodes,
        edges,
        targets,
        parameters.scale
    )

    del nodes
    del edges
    del targets
    del model

    return test_loss


# ======================================================================
# ZAVRSNO UCENJE
#
# Trening obuhvata svih n-1 istorijskih prelaza.
#
# Nakon treninga ponovo prolazim kroz svih n poznatih kola.
#
# Zavrsno skriveno stanje koristi poslednje poznato kolo
# i predstavlja osnovu predikcije sledeceg kola.
# ======================================================================

def fit_final_distribution(
    dataset,
    parameters
):

    full_size = len(
        dataset.targets
    )

    if full_size != len(dataset.draws) - 1:

        raise RuntimeError(
            "Zavrsni trening ne sadrzi celu istoriju."
        )

    model = train_model(
        dataset,
        full_size,
        parameters.hidden_size,
        parameters.epochs
    )

    with torch.no_grad():

        model.eval()

        hidden_sequence, final_state = model.encode(
            dataset.inputs
        )

        final_hidden = hidden_sequence[
            -1:
        ]

        nodes, edges = model.decode(
            final_hidden
        )

        nodes = (
            nodes.to(torch.float64)
            * parameters.scale
        )

        edges = (
            edges.to(torch.float64)
            * parameters.scale
        )

        verify_potential_bounds(
            nodes,
            edges
        )

        log_partition = log_partition_function(
            nodes,
            edges
        )

        distribution = Distribution(
            nodes=(
                nodes[0]
                .cpu()
                .numpy()
                .copy()
            ),
            edges=(
                edges[0]
                .cpu()
                .numpy()
                .copy()
            ),
            log_partition=float(
                log_partition[0].cpu().item()
            )
        )

        hidden = (
            final_state[0, 0]
            .cpu()
            .numpy()
            .copy()
        )

    del model

    return distribution, hidden


# ======================================================================
# SKOR I VEROVATNOCA JEDNE SEDMORKE
# ======================================================================

def combination_score(
    distribution,
    numbers
):

    indices = np.sort(
        np.asarray(
            numbers,
            dtype=np.intp
        )
    )

    n = len(
        distribution.nodes
    )

    if len(indices) != K:

        raise ValueError(
            "Potrebno je sedam brojeva."
        )

    if len(np.unique(indices)) != K:

        raise ValueError(
            "Sedmorka sadrzi duplikate."
        )

    if indices.min() < 0 or indices.max() >= n:

        raise ValueError(
            "Broj van prostora modela."
        )

    node_score = float(
        distribution.nodes[
            indices
        ].sum()
    )

    edge_score = float(
        distribution.edges[
            indices[:-1],
            indices[1:]
        ].sum()
    )

    return (
        node_score
        + edge_score
    )


def combination_probability(
    distribution,
    numbers
):

    score = combination_score(
        distribution,
        numbers
    )

    probability = math.exp(
        score
        - distribution.log_partition
    )

    if not math.isfinite(probability):

        raise RuntimeError(
            "Neispravna verovatnoca kombinacije."
        )

    if probability <= 0.0 or probability > 1.0 + 1.0e-10:

        raise RuntimeError(
            "Verovatnoca van dozvoljenog intervala."
        )

    return probability


# ======================================================================
# PROVERA NEXT KOMBINACIJE
# ======================================================================

def valid_next_numbers(
    numbers,
    n=N
):

    values = tuple(
        sorted(
            int(value)
            for value in numbers
        )
    )

    if len(values) != K:

        return False

    if len(set(values)) != K:

        return False

    if min(values) < 0 or max(values) >= n:

        return False

    for index in range(
        K - MAX_CONSECUTIVE
    ):

        if (
            values[index + MAX_CONSECUTIVE]
            - values[index]
            == MAX_CONSECUTIVE
        ):

            return False

    return True


# ======================================================================
# EXACT VITERBI MAP
#
# Stanje:
#
# DP[k,j,r]
#
# k = broj izabranih brojeva
#
# j = poslednji izabrani broj
#
# r = duzina zavrsnog uzastopnog niza
#
# Prelaz iz prethodnog broja i u broj j:
#
# DP_new =
#
# DP_old + u(j) + v(i,j)
#
# Uslov:
#
# i < j
#
# Ako je j = i+1, duzina uzastopnog niza raste.
#
# U ostalim slucajevima pocinje novi niz duzine 1.
#
# Algoritam pronalazi globalni maksimum celokupnog
# naucenog skora uz dogovoreno NEXT ogranicenje.
# ======================================================================

def exact_viterbi_map(
    distribution,
    max_run=MAX_CONSECUTIVE
):

    nodes = distribution.nodes
    edges = distribution.edges

    n = len(nodes)

    scores = np.full(
        (
            K + 1,
            n,
            max_run + 1
        ),
        -np.inf,
        dtype=np.float64
    )

    parent_node = np.full(
        (
            K + 1,
            n,
            max_run + 1
        ),
        -1,
        dtype=np.int16
    )

    parent_run = np.full(
        (
            K + 1,
            n,
            max_run + 1
        ),
        -1,
        dtype=np.int16
    )

    path_counts = np.zeros(
        (
            K + 1,
            n,
            max_run + 1
        ),
        dtype=np.int64
    )

    # --------------------------------------------------------------
    # Inicijalizacija prvog broja.
    # --------------------------------------------------------------

    scores[1, :, 1] = nodes

    path_counts[1, :, 1] = 1

    # --------------------------------------------------------------
    # Viterbi rekurzija.
    # --------------------------------------------------------------

    for selected in range(
        2,
        K + 1
    ):

        for current in range(
            selected - 1,
            n
        ):

            # ------------------------------------------------------
            # Prethodni broj nije neposredno susedan.
            #
            # Novi uzastopni niz ima duzinu 1.
            # ------------------------------------------------------

            if current >= 2:

                previous_scores = scores[
                    selected - 1,
                    :current - 1,
                    1:
                ]

                candidates = (
                    previous_scores
                    + edges[
                        :current - 1,
                        current,
                        None
                    ]
                )

                maximum = float(
                    np.max(
                        candidates
                    )
                )

                if np.isfinite(maximum):

                    flat_index = int(
                        np.argmax(
                            candidates
                        )
                    )

                    previous_node, run_index = (
                        np.unravel_index(
                            flat_index,
                            candidates.shape
                        )
                    )

                    previous_run = (
                        int(run_index) + 1
                    )

                    scores[
                        selected,
                        current,
                        1
                    ] = (
                        maximum
                        + nodes[current]
                    )

                    parent_node[
                        selected,
                        current,
                        1
                    ] = previous_node

                    parent_run[
                        selected,
                        current,
                        1
                    ] = previous_run

                    candidate_counts = path_counts[
                        selected - 1,
                        :current - 1,
                        1:
                    ]

                    path_counts[
                        selected,
                        current,
                        1
                    ] = int(
                        candidate_counts[
                            candidates == maximum
                        ].sum()
                    )

            # ------------------------------------------------------
            # Prethodni broj je neposredno susedan.
            # ------------------------------------------------------

            previous_node = current - 1

            for run in range(
                2,
                min(
                    max_run,
                    selected
                ) + 1
            ):

                previous_score = scores[
                    selected - 1,
                    previous_node,
                    run - 1
                ]

                if not np.isfinite(
                    previous_score
                ):
                    continue

                scores[
                    selected,
                    current,
                    run
                ] = (
                    previous_score
                    + edges[
                        previous_node,
                        current
                    ]
                    + nodes[current]
                )

                parent_node[
                    selected,
                    current,
                    run
                ] = previous_node

                parent_run[
                    selected,
                    current,
                    run
                ] = run - 1

                path_counts[
                    selected,
                    current,
                    run
                ] = path_counts[
                    selected - 1,
                    previous_node,
                    run - 1
                ]

    # --------------------------------------------------------------
    # Izbor globalnog maksimuma.
    # --------------------------------------------------------------

    final_scores = scores[
        K,
        :,
        1:
    ]

    best_score = float(
        np.max(
            final_scores
        )
    )

    if not np.isfinite(
        best_score
    ):

        raise RuntimeError(
            "Viterbi nije pronasao dozvoljenu sedmorku."
        )

    flat_index = int(
        np.argmax(
            final_scores
        )
    )

    current, run_index = np.unravel_index(
        flat_index,
        final_scores.shape
    )

    current = int(current)

    run = int(run_index) + 1

    optimal_paths = int(
        path_counts[
            K,
            :,
            1:
        ][
            final_scores == best_score
        ].sum()
    )

    # --------------------------------------------------------------
    # Rekonstrukcija optimalne putanje.
    # --------------------------------------------------------------

    reversed_path = []

    for selected in range(
        K,
        0,
        -1
    ):

        reversed_path.append(
            current
        )

        if selected == 1:
            break

        previous_node = int(
            parent_node[
                selected,
                current,
                run
            ]
        )

        previous_run = int(
            parent_run[
                selected,
                current,
                run
            ]
        )

        if previous_node < 0 or previous_run < 1:

            raise RuntimeError(
                "Neispravna Viterbi rekonstrukcija."
            )

        current = previous_node
        run = previous_run

    best_combination = tuple(
        reversed(
            reversed_path
        )
    )

    if len(best_combination) != K:

        raise RuntimeError(
            "Viterbi putanja nema sedam brojeva."
        )

    if max_run == MAX_CONSECUTIVE:

        if not valid_next_numbers(
            best_combination,
            n=n
        ):

            raise RuntimeError(
                "Viterbi rezultat krsi NEXT pravila."
            )

    reconstructed_score = combination_score(
        distribution,
        best_combination
    )

    if not np.isclose(
        reconstructed_score,
        best_score,
        atol=1.0e-10,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Direktni i Viterbi skor nisu saglasni."
        )

    probability = combination_probability(
        distribution,
        best_combination
    )

    return (
        best_combination,
        probability,
        optimal_paths
    )


# ======================================================================
# NEZAVISNA NORMALIZACIJA U NUMPY
#
# Kontrola PyTorch Forward algoritma drugim izrazom
# u logaritamskom prostoru.
# ======================================================================

def independent_log_partition(
    nodes,
    edges
):

    n = len(nodes)

    current = nodes.astype(
        np.float64
    ).copy()

    for selected in range(
        2,
        K + 1
    ):

        following = np.full(
            n,
            -np.inf,
            dtype=np.float64
        )

        for destination in range(
            selected - 1,
            n
        ):

            values = (
                current[:destination]
                + edges[
                    :destination,
                    destination
                ]
            )

            following[
                destination
            ] = (
                nodes[destination]
                + np.logaddexp.reduce(
                    values
                )
            )

        current = following

    return float(
        np.logaddexp.reduce(
            current
        )
    )


# ======================================================================
# PROVERA FORWARD NORMALIZACIJE I MAP MAKSIMUMA
#
# Mali deterministicki prostor od 12 brojeva.
#
# Direktno enumerisem sve sedmorke i proveravamo:
#
# 1. Partition funkciju.
# 2. Ukupnu verovatnocu.
# 3. Dozvoljeni maksimum.
# 4. Neograniceni maksimum.
# ======================================================================

def verify_exact_model():

    n = 12

    indices = np.arange(
        n,
        dtype=np.float64
    )

    nodes = (
        0.35
        * np.sin(
            (indices + 1.0)
            * 0.73
        )
    )

    i, j = np.indices(
        (n, n)
    )

    edges = (
        0.25
        * np.cos(
            (i + 1.0)
            * (j + 2.0)
            / 9.0
        )
    )

    nodes_tensor = torch.as_tensor(
        nodes[None, :],
        dtype=torch.float64
    )

    edges_tensor = torch.as_tensor(
        edges[None, :, :],
        dtype=torch.float64
    )

    log_partition = float(
        log_partition_function(
            nodes_tensor,
            edges_tensor
        )[0].item()
    )

    reference_partition = independent_log_partition(
        nodes,
        edges
    )

    if not np.isclose(
        log_partition,
        reference_partition,
        atol=1.0e-11,
        rtol=1.0e-11
    ):

        raise RuntimeError(
            "Dve kontrole normalizacije nisu saglasne."
        )

    distribution = Distribution(
        nodes=nodes,
        edges=edges,
        log_partition=log_partition
    )

    direct_mass = 0.0

    direct_maximum = -1.0
    unrestricted_maximum = -1.0

    for subset in combinations(
        range(n),
        K
    ):

        probability = combination_probability(
            distribution,
            subset
        )

        direct_mass += probability

        unrestricted_maximum = max(
            unrestricted_maximum,
            probability
        )

        if valid_next_numbers(
            subset,
            n=n
        ):

            direct_maximum = max(
                direct_maximum,
                probability
            )

    if not np.isclose(
        direct_mass,
        1.0,
        atol=1.0e-11,
        rtol=0.0
    ):

        raise RuntimeError(
            "Kontrolna GRU raspodela nije normalizovana."
        )

    (
        _,
        optimized_probability,
        _
    ) = exact_viterbi_map(
        distribution
    )

    if not np.isclose(
        optimized_probability,
        direct_maximum,
        atol=1.0e-12,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Viterbi nije pronasao dozvoljeni maksimum."
        )

    (
        _,
        optimized_unrestricted,
        _
    ) = exact_viterbi_map(
        distribution,
        max_run=K
    )

    if not np.isclose(
        optimized_unrestricted,
        unrestricted_maximum,
        atol=1.0e-12,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Viterbi nije pronasao globalni maksimum."
        )


# ======================================================================
# NUMERICKA PROVERA GRADIJENTA
#
# Uporedjujem PyTorch automatsku diferencijaciju
# sa nezavisnom centralnom konacnom razlikom.
#
# Kontrolisem i pojedinacne potencijale i veze.
# ======================================================================

def verify_gradient():

    n = 10

    indices = torch.arange(
        n,
        dtype=torch.float64
    )

    nodes = (
        0.20
        * torch.sin(
            (indices + 1.0)
            * 0.81
        )
    ).reshape(
        1,
        n
    )

    edges = (
        0.15
        * torch.cos(
            (indices[:, None] + 1.0)
            * (indices[None, :] + 2.0)
            / 7.0
        )
    ).reshape(
        1,
        n,
        n
    )

    nodes.requires_grad_(True)
    edges.requires_grad_(True)

    targets = torch.tensor(
        [
            [0, 1, 3, 4, 6, 8, 9]
        ],
        dtype=torch.long
    )

    loss = structured_nll(
        nodes,
        edges,
        targets
    )

    node_gradient, edge_gradient = torch.autograd.grad(
        loss,
        (
            nodes,
            edges
        )
    )

    step = 1.0e-5

    with torch.no_grad():

        for index in range(n):

            positive = nodes.detach().clone()
            negative = nodes.detach().clone()

            positive[0, index] += step
            negative[0, index] -= step

            positive_loss = structured_nll(
                positive,
                edges,
                targets
            ).item()

            negative_loss = structured_nll(
                negative,
                edges,
                targets
            ).item()

            numerical = (
                positive_loss
                - negative_loss
            ) / (2.0 * step)

            analytical = float(
                node_gradient[
                    0,
                    index
                ].item()
            )

            if not np.isclose(
                analytical,
                numerical,
                atol=1.0e-7,
                rtol=1.0e-6
            ):

                raise RuntimeError(
                    "Neispravan gradijent potencijala broja."
                )

        for first, second in (
            (0, 1),
            (0, 3),
            (1, 3),
            (3, 4),
            (4, 6),
            (6, 8),
            (7, 9),
            (8, 9)
        ):

            positive = edges.detach().clone()
            negative = edges.detach().clone()

            positive[
                0,
                first,
                second
            ] += step

            negative[
                0,
                first,
                second
            ] -= step

            positive_loss = structured_nll(
                nodes,
                positive,
                targets
            ).item()

            negative_loss = structured_nll(
                nodes,
                negative,
                targets
            ).item()

            numerical = (
                positive_loss
                - negative_loss
            ) / (2.0 * step)

            analytical = float(
                edge_gradient[
                    0,
                    first,
                    second
                ].item()
            )

            if not np.isclose(
                analytical,
                numerical,
                atol=1.0e-7,
                rtol=1.0e-6
            ):

                raise RuntimeError(
                    "Neispravan gradijent potencijala veze."
                )


# ======================================================================
# KONTROLA NULTIH POTENCIJALA
#
# Kada su svi potencijali nula:
#
# Z = C(39,7)
#
# Ova provera sluzi samo za kontrolu matematike.
# ======================================================================

def verify_zero_potentials():

    nodes = torch.zeros(
        (1, N),
        dtype=torch.float64
    )

    edges = torch.zeros(
        (1, N, N),
        dtype=torch.float64
    )

    calculated = float(
        log_partition_function(
            nodes,
            edges
        )[0].item()
    )

    expected = math.log(
        TOTAL_COMBINATIONS
    )

    if not np.isclose(
        calculated,
        expected,
        atol=1.0e-11,
        rtol=0.0
    ):

        raise RuntimeError(
            "Neispravna kontrola nultih potencijala."
        )


# ======================================================================
# PROVERA HRONOLOGIJE GRU MREZE
#
# Izmena buducih ulaza ne sme promeniti ranija
# skrivena stanja i ranije prediktivne potencijale.
# ======================================================================

@torch.no_grad()
def verify_causality():

    model = create_model(
        HIDDEN_SIZES[0]
    )

    model.eval()

    indices = torch.arange(
        20 * INPUT_SIZE,
        dtype=MODEL_DTYPE
    ).reshape(
        20,
        INPUT_SIZE
    )

    first = torch.sin(
        indices * 0.017
    )

    second = first.clone()

    second[12:] = torch.cos(
        indices[12:] * 0.031
    )

    nodes_first, edges_first, _ = model(
        first
    )

    nodes_second, edges_second, _ = model(
        second
    )

    if not torch.allclose(
        nodes_first[:12],
        nodes_second[:12],
        atol=1.0e-6,
        rtol=1.0e-6
    ):

        raise RuntimeError(
            "Buduci ulazi menjaju ranije GRU potencijale."
        )

    if not torch.allclose(
        edges_first[:12],
        edges_second[:12],
        atol=1.0e-6,
        rtol=1.0e-6
    ):

        raise RuntimeError(
            "Buduci ulazi menjaju ranije GRU veze."
        )


# ======================================================================
# FORMATIRANJE
# ======================================================================

def format_numbers(numbers):

    return " ".join(
        f"{int(number):02d}"
        for number in numbers
    )


# ======================================================================
# JEDAN NEZAVISAN MODEL ZA JEDAN CSV
# ======================================================================

def run_model(path):

    draws = load_csv(
        path
    )

    dataset = prepare_dataset(
        draws
    )

    size = len(
        dataset.targets
    )

    train_end = int(
        size * TRAIN_RATIO
    )

    validation_end = int(
        size
        * (
            TRAIN_RATIO
            + VALIDATION_RATIO
        )
    )

    if not (
        0 < train_end
        < validation_end
        < size
    ):

        raise RuntimeError(
            "Neispravna hronoloska podela."
        )

    # --------------------------------------------------------------
    # VALIDACIJA
    # --------------------------------------------------------------

    parameters, validation_loss = select_parameters(
        dataset,
        train_end,
        validation_end
    )

    # --------------------------------------------------------------
    # NEZAVISNI TEST
    # --------------------------------------------------------------

    test_loss = evaluate_test(
        dataset,
        validation_end,
        parameters
    )

    # --------------------------------------------------------------
    # ZAVRSNO UCENJE NA CELOJ ISTORIJI
    # --------------------------------------------------------------

    distribution, hidden_state = fit_final_distribution(
        dataset,
        parameters
    )

    # --------------------------------------------------------------
    # Nezavisna provera zavrsne normalizacije.
    # --------------------------------------------------------------

    reference_partition = independent_log_partition(
        distribution.nodes,
        distribution.edges
    )

    if not np.isclose(
        reference_partition,
        distribution.log_partition,
        atol=1.0e-10,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Zavrsna GRU normalizacija nije ispravna."
        )

    # --------------------------------------------------------------
    # Provera degeneracije potencijala.
    # --------------------------------------------------------------

    node_spread = float(
        np.ptp(
            distribution.nodes
        )
    )

    active_edges = distribution.edges[
        np.triu_indices(
            N,
            k=1
        )
    ]

    edge_spread = float(
        np.ptp(
            active_edges
        )
    )

    if (
        node_spread <= EPS
        and edge_spread <= EPS
    ):

        raise RuntimeError(
            "GRU je proizveo degenerisanu raspodelu."
        )

    # --------------------------------------------------------------
    # EXACT VITERBI NEXT
    # --------------------------------------------------------------

    (
        best_combination,
        best_probability,
        optimal_paths
    ) = exact_viterbi_map(
        distribution
    )

    next_numbers = tuple(
        int(number) + 1
        for number in best_combination
    )

    # --------------------------------------------------------------
    # Kontrola maksimuma bez NEXT ogranicenja.
    # --------------------------------------------------------------

    (
        unrestricted,
        unrestricted_probability,
        _
    ) = exact_viterbi_map(
        distribution,
        max_run=K
    )

    if best_probability > (
        unrestricted_probability
        * (1.0 + 1.0e-10)
    ):

        raise RuntimeError(
            "Ograniceni maksimum je veci "
            "od globalnog maksimuma."
        )

    # --------------------------------------------------------------
    # KRATAK ISPIS
    # --------------------------------------------------------------

    print(path.name)

    print(
        f"VALIDACIJA | NLL {validation_loss:.8f}"
    )

    print(
        f"TEST       | NLL {test_loss:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(next_numbers)}"
    )

    if optimal_paths > 1:

        print(
            f"JEDNAKI MAP MAKSIMUMI | {optimal_paths}"
        )

    # --------------------------------------------------------------
    # OPCIONA DIJAGNOSTIKA
    # --------------------------------------------------------------

    if DETAILS:

        print(
            f"KOLA       | {len(draws)}"
        )

        print(
            f"PRELAZI    | {size}"
        )

        print(
            f"TRENING    | {train_end}"
        )

        print(
            f"VALIDACIJA | {validation_end - train_end}"
        )

        print(
            f"TEST       | {size - validation_end}"
        )

        print(
            f"HIDDEN     | {parameters.hidden_size}"
        )

        print(
            f"EPOCHS     | {parameters.epochs}"
        )

        print(
            f"SCALE      | {parameters.scale:.6f}"
        )

        print(
            f"INPUT SIZE | {INPUT_SIZE}"
        )

        print(
            f"EDGE RANK  | {INTERACTION_RANK}"
        )

        print(
            f"H NORM     | {np.linalg.norm(hidden_state):.10f}"
        )

        print(
            f"LOG Z      | {distribution.log_partition:.12f}"
        )

        print(
            f"P(NEXT)    | {best_probability:.14e}"
        )

        print(
            f"NODE RANGE | {node_spread:.10f}"
        )

        print(
            f"EDGE RANGE | {edge_spread:.10f}"
        )

        if unrestricted != best_combination:

            raw_numbers = tuple(
                int(number) + 1
                for number in unrestricted
            )

            print(
                f"RAW MAP    | {format_numbers(raw_numbers)}"
            )

            print(
                f"RAW P      | {unrestricted_probability:.14e}"
            )

    print()

    result = ModelResult(
        path=path,
        draws=draws,
        parameters=parameters,
        validation=validation_loss,
        test=test_loss,
        next_numbers=next_numbers,
        next_probability=best_probability,
        nodes=distribution.nodes.copy(),
        edges=distribution.edges.copy(),
        hidden_state=hidden_state.copy(),
        log_partition=distribution.log_partition
    )

    del dataset

    return result


# ======================================================================
# PROVERA ISTIH NEXT REZULTATA
#
# Razlika dve log-verovatnoce takodje ima strukturu
# individualnih i susednih potencijala.
#
# Maksimum i minimum te razlike proveravam 
# Viterbi algoritmom bez ogranicenja uzastopnih brojeva.
#
# Time proveravam da li su dve raspodele zaista iste
# na celom prostoru sedmorki.
# ======================================================================

def maximum_path_score(
    nodes,
    edges
):

    n = len(nodes)

    current = nodes.astype(
        np.float64
    ).copy()

    for selected in range(
        2,
        K + 1
    ):

        following = np.full(
            n,
            -np.inf,
            dtype=np.float64
        )

        for destination in range(
            selected - 1,
            n
        ):

            following[destination] = (
                nodes[destination]
                + np.max(
                    current[:destination]
                    + edges[
                        :destination,
                        destination
                    ]
                )
            )

        current = following

    return float(
        np.max(current)
    )


def distribution_log_difference(
    first,
    second
):

    node_difference = (
        first.nodes
        - second.nodes
    )

    edge_difference = (
        first.edges
        - second.edges
    )

    partition_difference = (
        first.log_partition
        - second.log_partition
    )

    maximum = (
        maximum_path_score(
            node_difference,
            edge_difference
        )
        - partition_difference
    )

    minimum = (
        -maximum_path_score(
            -node_difference,
            -edge_difference
        )
        - partition_difference
    )

    return max(
        abs(maximum),
        abs(minimum)
    )


def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.draws,
            second.draws
        )

        maximum_log_difference = (
            distribution_log_difference(
                first,
                second
            )
        )

        same_distribution = (
            maximum_log_difference <= 1.0e-10
        )

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(first.path.name)
        print(second.path.name)

        if same_history:

            print(
                "Ulazne istorije su identicne."
            )

        elif same_distribution:

            print(
                "UPOZORENJE | Razlicite istorije daju "
                "istu GRU raspodelu."
            )

        else:

            print(
                "Razlicite GRU raspodele imaju "
                "isti dozvoljeni MAP maksimum."
            )

        if DETAILS:

            print(
                f"MAX LOG DIFF | {maximum_log_difference:.12e}"
            )

            print(
                f"P1           | {first.next_probability:.14e}"
            )

            print(
                f"P2           | {second.next_probability:.14e}"
            )

            if (
                first.hidden_state.shape
                == second.hidden_state.shape
            ):

                hidden_difference = float(
                    np.linalg.norm(
                        first.hidden_state
                        - second.hidden_state
                    )
                )

                print(
                    f"HIDDEN DIFF  | {hidden_difference:.12f}"
                )

        print()


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 66)
    print("ML GRU V1")
    print("Gated Recurrent Unit | Full Historical BPTT")
    print("Dynamic Pairwise Distribution | Exact Viterbi MAP")
    print("=" * 66)
    print()

    # --------------------------------------------------------------
    # Interne deterministicke matematicke provere.
    # --------------------------------------------------------------

    verify_zero_potentials()

    verify_exact_model()

    verify_gradient()

    verify_causality()

    if DETAILS:

        print(
            f"PYTORCH    | {torch.__version__}"
        )

        print(
            f"DEVICE     | {DEVICE}"
        )

        print(
            f"THREADS    | {torch.get_num_threads()}"
        )

        print(
            f"KOMBINACIJE| {TOTAL_COMBINATIONS}"
        )

        print()

    results = []

    for path in FILES:

        result = run_model(
            path
        )

        results.append(result)

    check_duplicate_results(
        results
    )

    print("=" * 66)


# ======================================================================
# POKRETANJE
# ======================================================================

if __name__ == "__main__":

    main()



"""
==================================================================
ML GRU V1
Gated Recurrent Unit | Full Historical BPTT
Dynamic Pairwise Distribution | Exact Viterbi MAP
==================================================================

loto7_4736_k99.csv
VALIDACIJA | NLL 16.54671285
TEST       | NLL 16.54793188
NEXT       | 08 11 18 26 33 38 39

loto7_4736_k99_loto_2990.csv
VALIDACIJA | NLL 16.54342310
TEST       | NLL 16.55215039
NEXT       | 04 05 09 15 16 25 31

loto7_4736_k99_loto_plus_1746.csv
VALIDACIJA | NLL 16.54817657
TEST       | NLL 16.54479390
NEXT       | 07 11 16 19 20 34 35

==================================================================
"""



"""
GRU (Gated Recurrent Unit).

- Uči vremenske zavisnosti između uzastopnih kola.
- Adaptivno odlučuje koje informacije iz prošlosti zadržava i zaboravlja.
- Ima manje parametara od LSTM-a, što odgovara veličini moja tri CSV-a.
- Omogućava obradu kompletne istorije kroz rekurentno stanje.
- Pogodan je za M1 sa 16 GB RAM-a.

GRU sa učenjem zajedničke raspodele sedam brojeva, sopstvenom funkcijom greške i egzaktnim dekoderom kombinacije.


Deep Learning
- GRU sa adaptivnim pamćenjem kompletne istorije.
- Deterministička inicijalizacija neuronske mreže.
- Učenje dinamičkih zavisnosti između brojeva.
- Sopstvena funkcija greške za zajedničku raspodelu sedmorke.
- Backpropagation Through Time (BPTT).
- Egzaktna normalizacija i Viterbi MAP dekoder.
- Hronološka validacija i nezavisni test.

Koristim PyTorch na CPU-u, prilagođeno M1 sa 16 GB RAM-a. 


Posebnost ovog modela je zajedničko učenje memorije istorijskih kola i promenljivih veza između brojeva. 
GRU tokom obuke dobija gradijent iz verovatnoće kompletne sedmorke.

Arhitektura koristi standardni PyTorch GRU, uz sopstvenu determinističku inicijalizaciju, funkciju greške i dekoder.

Ugrađene su provere gradijenta, normalizacije, hronologije i globalnog maksimuma.
"""
