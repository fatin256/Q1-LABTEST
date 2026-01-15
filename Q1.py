import numpy as np
import pandas as pd
import streamlit as st


# -------------------- Q1(b) Fitness --------------------
def fitness_peak_40(bits: np.ndarray) -> float:
    """
    Chromosome length = 80
    Maximum fitness = 80 when number of ones = 40

    A simple fitness that peaks at 40 ones:
    fitness = 80 - 2*abs(ones - 40)
    - If ones = 40 => 80
    - If ones = 0 or 80 => 0
    """
    ones = int(bits.sum())
    fit = 80 - 2 * abs(ones - 40)
    return float(max(0, fit))


# -------------------- GA Operators (simple) --------------------
def init_population(pop_size: int, chrom_len: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 2, size=(pop_size, chrom_len), dtype=np.int8)


def tournament_select(pop: np.ndarray, fit: np.ndarray, rng: np.random.Generator, k: int = 3) -> np.ndarray:
    idx = rng.integers(0, len(pop), size=k)
    best = idx[np.argmax(fit[idx])]
    return pop[best].copy()


def one_point_crossover(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    point = int(rng.integers(1, len(p1)))
    c1 = np.concatenate([p1[:point], p2[point:]])
    c2 = np.concatenate([p2[:point], p1[point:]])
    return c1, c2


def mutate(bits: np.ndarray, rng: np.random.Generator, mut_rate: float = 0.01) -> np.ndarray:
    mask = rng.random(bits.shape) < mut_rate
    bits = bits.copy()
    bits[mask] = 1 - bits[mask]
    return bits


# -------------------- Run GA (fixed by question) --------------------
def run_ga_q1b(seed: int = 42):
    POP_SIZE = 300
    CHROM_LEN = 80
    GENERATIONS = 50
    ELITE_RATE = 0.05      # keep best 5%
    MUT_RATE = 0.01        # simple mutation rate

    rng = np.random.default_rng(seed)
    pop = init_population(POP_SIZE, CHROM_LEN, rng)

    history = []

    for gen in range(1, GENERATIONS + 1):
        fit = np.array([fitness_peak_40(ind) for ind in pop], dtype=float)

        best_idx = int(np.argmax(fit))
        best_fit = float(fit[best_idx])
        avg_fit = float(fit.mean())
        best_ones = int(pop[best_idx].sum())

        history.append({"generation": gen, "best": best_fit, "avg": avg_fit, "best_ones": best_ones})

        # ---- Elitism ----
        elite_n = max(1, int(ELITE_RATE * POP_SIZE))
        elite_idx = np.argsort(fit)[-elite_n:]
        elites = pop[elite_idx].copy()

        # ---- Create next generation ----
        new_pop = []
        while len(new_pop) < POP_SIZE - elite_n:
            p1 = tournament_select(pop, fit, rng, k=3)
            p2 = tournament_select(pop, fit, rng, k=3)

            c1, c2 = one_point_crossover(p1, p2, rng)

            c1 = mutate(c1, rng, MUT_RATE)
            c2 = mutate(c2, rng, MUT_RATE)

            new_pop.append(c1)
            if len(new_pop) < POP_SIZE - elite_n:
                new_pop.append(c2)

        pop = np.vstack([np.array(new_pop, dtype=np.int8), elites])

    # final best
    fit = np.array([fitness_peak_40(ind) for ind in pop], dtype=float)
    best_idx = int(np.argmax(fit))
    best_bits = pop[best_idx].copy()
    best_fit = float(fit[best_idx])
    best_ones = int(best_bits.sum())

    return best_bits, best_fit, best_ones, pd.DataFrame(history)


# -------------------- Streamlit UI --------------------
st.set_page_config(page_title="Q1(b) GA", page_icon="🧬", layout="wide")
st.title("Q1(b) Genetic Algorithm — 80-bit pattern (Peak at 40 ones)")

st.write(
    """
**Fixed parameters (as required):**
- Population = 300  
- Chromosome length = 80 bits  
- Generations = 50  
- Fitness max = 80 when number of ones = 40  
"""
)

seed = st.number_input("Random seed", min_value=0, max_value=2**32 - 1, value=42)

if st.button("Run GA (Q1b)", type="primary"):
    best_bits, best_fit, best_ones, hist = run_ga_q1b(seed=int(seed))

    st.success(f"Best fitness: {best_fit:.0f} / 80   |   Number of ones: {best_ones} (target = 40)")

    st.subheader("Best 80-bit Pattern")
    st.code("".join(map(str, best_bits.tolist())), language="text")

    st.subheader("Fitness over Generations")
    st.line_chart(hist.set_index("generation")[["best", "avg"]])

    st.subheader("Best ones count over Generations")
    st.line_chart(hist.set_index("generation")[["best_ones"]])

    st.subheader("Generation Table (first 10 rows)")
    st.dataframe(hist.head(10), use_container_width=True)
