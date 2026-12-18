"""
Systematic Experimental Evaluation Suite for ga_original.py
Preserves the exact logic of ga_original.py without modification.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import time
import random
import statistics
import pandas as pd
import matplotlib.pyplot as plt

import week1_complete as ga  # Your unmodified source code

# ==========================================
# 1. EXPERIMENT CONFIGURATION
# ==========================================
SEEDS = [42, 101, 202, 303, 404]
WORD_COUNTS = [10, 50, 90, 130, 170, 210, 250, 300]

MUTATION_RATES = {
    "Low": 0.001,
    "Medium": 0.01,
    "High": 0.1,
}
POP_SIZES = {
    "Small": 50,
    "Medium": 100,
    "Large": 200,
}

# Note: Keep 5000 to match ga_original.py exactly.
# For a quick dry-run test, you can temporarily lower this to 500.
MAX_GENS = ga.MAX_GENERATIONS

OUTPUT_DIR = "experiment_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. TEST DATASET GENERATION
# ==========================================
PATTERN_PHRASES = [
    "super mario jumps over green pipes",
    "super mario runs fast and jumps high",
    "red mushroom power up makes mario big",
    "gold coins shine bright in the sky",
    "goomba walks left and mario jumps over",
]

DIVERSE_VOCAB = [
    "algorithm", "velocity", "quantum", "nebula", "crimson", "labyrinth", "horizon",
    "paradox", "catalyst", "obsidian", "zephyr", "mosaic", "kinetic", "prism",
    "eclipse", "vortex", "cipher", "glacier", "falcon", "summit", "anchor",
    "beacon", "cascade", "delta", "ember", "fjord", "granite", "harbor",
    "ivory", "jasper", "kelvin", "lantern", "meadow", "nexus", "oracle",
    "phantom", "quartz", "riddle", "saffron", "timber", "umbra", "velvet",
    "walnut", "xenon", "yonder", "zenith", "acoustic", "brisk", "cobalt",
    "dormant", "elastic", "fragile", "gilded", "hollow", "indigo", "jagged",
    "lucid", "magnetic", "nimble", "opaque", "placid", "radiant", "silent",
    "tactile", "urgent", "vivid", "winding", "yielding", "zealous", "abrupt",
    "beneath", "crafted", "drifting", "echoing", "forged", "gliding", "hovering",
    "ignited", "journey", "kindled", "looming", "mending", "navigating", "orbiting",
    "pivoting", "quivering", "roaming", "shifting", "tracing", "unfolding",
    "venturing", "weaving", "yielding", "ascending", "balancing", "curving",
    "diverging", "emerging", "flowing", "gathering", "harmonizing", "illuminating",
    "juxtapose", "kaleidoscope", "luminous", "meridian", "nocturnal", "overture",
    "pendulum", "quintessence", "resonance", "solstice", "trajectory", "ultraviolet",
    "vermilion", "wavelength", "xylograph", "yearning", "zodiac", "archipelago",
    "barometer", "chronicle", "diaphragm", "equinox", "filament", "geodesic",
    "hemisphere", "isometric", "jubilant", "kilometer", "logarithm", "monolith",
    "numerator", "oscillate", "perimeter", "quadrant", "reciprocal", "spectrum",
    "telemetry", "unanimous", "vector", "whirlpool", "yesteryear", "zeppelin",
    "amber", "basalt", "cedar", "drizzle", "estuary", "flint", "grotto",
    "heath", "isthmus", "jungle", "knoll", "lagoon", "marsh", "niche",
    "oasis", "prairie", "quarry", "ravine", "savanna", "tundra", "upland",
    "valley", "wetland", "xeric", "yard", "zone", "albatross", "badger",
    "cheetah", "dolphin", "ermine", "flamingo", "gazelle", "heron", "iguana",
    "jackal", "kingfisher", "lemur", "marmot", "narwhal", "ocelot", "pelican",
    "quetzal", "raccoon", "salamander", "toucan", "urchin", "viper", "walrus",
    "xerus", "yak", "zebra", "avocado", "bergamot", "cardamom", "dandelion",
    "elderberry", "fennel", "ginger", "hibiscus", "iris", "jasmine", "kumquat",
    "lavender", "marigold", "nutmeg", "oregano", "paprika", "quince", "rosemary",
    "safflower", "tarragon", "uva", "vanilla", "wisteria", "xanthium", "yarrow",
    "zinnia", "anagram", "ballad", "cadence", "dialect", "epilogue", "fable",
    "glossary", "haiku", "idiom", "jargon", "keynote", "lexicon", "metaphor",
    "narrative", "ode", "proverb", "quatrain", "rhetoric", "sonnet", "thesis",
    "utterance", "verse", "wordplay", "xenium", "yarn", "zeugma", "abacus",
    "beaker", "caliper", "dynamo", "eyepiece", "fulcrum", "gyroscope", "hydrometer",
    "injector", "junction", "kiln", "lever", "manometer", "nozzle", "oscilloscope",
    "pipette", "quiver", "ratchet", "sextant", "turbine", "umbilical", "valve",
    "winch", "xylem", "yoke", "zipper", "breeze", "cinder", "dewdrop", "flurry",
    "gust", "hail", "icicle", "jetstream", "lightning", "monsoon", "nimbus",
    "overcast", "precipitation", "squall", "tempest", "updraft", "vapor", "wind",
    "zephyrus", "aurora", "comet", "dwarf", "exoplanet", "flare", "galaxy",
    "halo", "interstellar", "jovian", "kuiper", "lunar", "meteor", "nova",
    "orbit", "pulsar", "quasar", "redgiant", "supernova", "transit", "universe",
    "void", "wormhole", "xray", "yellowstar", "zenithal",
]


def generate_pattern_sentence(word_count):
    words = []
    idx = 0
    while len(words) < word_count:
        phrase_words = PATTERN_PHRASES[idx % len(PATTERN_PHRASES)].split()
        words.extend(phrase_words)
        idx += 1
    sentence = " ".join(words[:word_count])
    return sentence[0].upper() + sentence[1:]


def generate_random_sentence(word_count, seed=999):
    rng = random.Random(seed + word_count)
    pool = DIVERSE_VOCAB.copy()
    rng.shuffle(pool)
    words = []
    while len(words) < word_count:
        if not pool:
            pool = DIVERSE_VOCAB.copy()
            rng.shuffle(pool)
        w = pool.pop()
        # Randomly capitalize some words to utilize uppercase characters in CHARS
        if rng.random() < 0.2:
            w = w.capitalize()
        words.append(w)
    sentence = " ".join(words[:word_count])
    return sentence[0].upper() + sentence[1:]


def build_datasets():
    datasets = []
    tc_id = 1
    for wc in WORD_COUNTS:
        for category, gen_fn in [
            ("Pattern-Based", generate_pattern_sentence),
            ("Random-Patternless", generate_random_sentence),
        ]:
            text = gen_fn(wc)
            # Validate all characters are in ga.CHARS
            assert all(c in ga.CHARS for c in text), f"Invalid char in {category} {wc}"
            words = text.split()
            datasets.append({
                "test_case_id": f"TC_{tc_id:02d}",
                "category": category,
                "word_count": len(words),
                "char_count": len(text),
                "unique_words": len(set(w.lower() for w in words)),
                "unique_chars": len(set(text)),
                "lexical_diversity": round(len(set(w.lower() for w in words)) / len(words), 4),
                "text": text,
            })
            tc_id += 1
    df = pd.DataFrame(datasets)
    df.to_csv(os.path.join(OUTPUT_DIR, "test_datasets.csv"), index=False)
    print(f"Saved {len(df)} test cases to {OUTPUT_DIR}/test_datasets.csv")
    return df


# ==========================================
# 3. EXTERNAL RUNNER FOR UNMODIFIED GA
# ==========================================
def run_ga_once(target_text, pop_size, mutation_rate, max_generations, seed):
    """
    Executes the exact algorithm from ga_original.py with a fixed seed,
    returning structured metrics without modifying ga_original.py's logic.
    """
    random.seed(seed)

    # Set module globals used by ga_original functions
    ga.TARGET = target_text
    ga.N = len(target_text)
    ga.POP_SIZE = pop_size
    ga.MUTATION_RATE = mutation_rate
    ga.MAX_GENERATIONS = max_generations

    start_time = time.perf_counter()

    # Exact logic from ga_original.main()
    POPULATION = []
    for _ in range(ga.POP_SIZE):
        POPULATION.append(ga.random_string())

    generation = 1
    best_score = 0
    converged = False

    while generation <= ga.MAX_GENERATIONS:
        best_string = max(POPULATION, key=ga.fitness)
        score = ga.fitness(best_string)
        best_score = score

        if score == ga.N:
            converged = True
            break

        new_pop = [best_string]
        length = 1
        while length < ga.POP_SIZE:
            parent_1 = ga.pick_parent(POPULATION)
            parent_2 = ga.pick_parent(POPULATION)

            child = ga.crossover(parent_1, parent_2)
            # Pass mutation_rate explicitly because Python binds default args at import time
            child = ga.mutate(child, rate=mutation_rate)
            new_pop.append(child)
            length += 1

        POPULATION = new_pop
        generation += 1

    exec_time = time.perf_counter() - start_time
    gens_used = generation if converged else ga.MAX_GENERATIONS

    return {
        "final_fitness": best_score,
        "fitness_pct": (best_score / ga.N) * 100.0,
        "generations_used": gens_used,
        "converged": int(converged),
        "exec_time_sec": exec_time,
    }


# ==========================================
# 4. RUN CONTROLLED EXPERIMENTS
# ==========================================
def _worker(task):
    tc_id, meta, pop, mut, run_idx, seed = task
    res = run_ga_once(meta["text"], pop, mut, MAX_GENS, seed)
    return {
        "test_case_id": tc_id,
        "category": meta["category"],
        "word_count": meta["word_count"],
        "char_count": meta["char_count"],
        "unique_words": meta["unique_words"],
        "unique_chars": meta["unique_chars"],
        "mutation_rate": mut,
        "population_size": pop,
        "run_number": run_idx,
        "seed": seed,
        **res,
    }

def run_all_experiments(datasets_df):
    # Build unique set of (test_case_id, pop_size, mut_rate) configurations
    configs = set()

    # Exp A: All 16 test cases at baseline (POP=100, MUT=0.005)
    for tc_id in datasets_df["test_case_id"]:
        configs.add((tc_id, POP_SIZES["Medium"], MUTATION_RATES["Medium"]))

    # Exp B: Mutation Rate x Length (Lengths 10, 90, 210, 300; POP=100)
    for wc in [10, 90, 210, 300]:
        for tc_id in datasets_df[datasets_df["word_count"] == wc]["test_case_id"]:
            for mut in MUTATION_RATES.values():
                configs.add((tc_id, POP_SIZES["Medium"], mut))

    # Exp C: Population Size (Lengths 10, 90, 210; MUT=0.005)
    for wc in [10, 90, 210]:
        for tc_id in datasets_df[datasets_df["word_count"] == wc]["test_case_id"]:
            for pop in POP_SIZES.values():
                configs.add((tc_id, pop, MUTATION_RATES["Medium"]))

    # Exp D: Pop Size x Mutation Rate Interaction (Length 90, full 3x3 grid)
    for tc_id in datasets_df[datasets_df["word_count"] == 90]["test_case_id"]:
        for pop in POP_SIZES.values():
            for mut in MUTATION_RATES.values():
                configs.add((tc_id, pop, mut))

    configs = sorted(list(configs))
    total_runs = len(configs) * len(SEEDS)
    print(f"Running {len(configs)} unique configurations x {len(SEEDS)} seeds = {total_runs} total runs...")

    tc_lookup = datasets_df.set_index("test_case_id").to_dict(orient="index")
    tasks = []
    for tc_id, pop, mut in configs:
        meta = tc_lookup[tc_id]
        for run_idx, seed in enumerate(SEEDS, start=1):
            tasks.append((tc_id, meta, pop, mut, run_idx, seed))
    
    raw_rows = []
    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(_worker, t) for t in tasks]
        for i, future in enumerate(as_completed(futures), start=1):
            raw_rows.append(future.result())
            if i % 25 == 0 or i == len(tasks):
                print(f"Progress: {i}/{len(tasks)} runs completed...")
    
    raw_df = pd.DataFrame(raw_rows).sort_values(
        ["test_case_id", "population_size", "mutation_rate", "run_number"]
    )
    
    agg_df = (
        raw_df.groupby(
            ["test_case_id", "category", "word_count", "char_count",
             "unique_words", "unique_chars", "mutation_rate", "population_size"],
            as_index=False
        )
        .agg(
            mean_fitness_pct=("fitness_pct", "mean"),
            std_fitness_pct=("fitness_pct", "std"),
            mean_generations=("generations_used", "mean"),
            std_generations=("generations_used", "std"),
            convergence_rate_pct=("converged", lambda s: s.mean() * 100.0),
            mean_exec_time_sec=("exec_time_sec", "mean"),
            std_exec_time_sec=("exec_time_sec", "std"),
        )
    )

    raw_df.to_csv(os.path.join(OUTPUT_DIR, "raw_results.csv"), index=False)
    agg_df.to_csv(os.path.join(OUTPUT_DIR, "aggregated_results.csv"), index=False)
    print("Saved raw_results.csv and aggregated_results.csv")
    return raw_df, agg_df


# ==========================================
# 5. PUBLICATION-QUALITY GRAPHS
# ==========================================
def generate_graphs(agg_df):
    plt.style.use("seaborn-v0_8-whitegrid")
    colors = {"Pattern-Based": "#1f77b4", "Random-Patternless": "#d62728"}
    markers = {"Pattern-Based": "o", "Random-Patternless": "s"}

    # Graph 1: Effect of Sentence Length (POP=100, MUT=0.005)
    df1 = agg_df[(agg_df["population_size"] == 100) & (agg_df["mutation_rate"] == 0.005)]
    fig, ax = plt.subplots(figsize=(8, 5))
    for cat in ["Pattern-Based", "Random-Patternless"]:
        sub = df1[df1["category"] == cat].sort_values("word_count")
        ax.errorbar(
            sub["word_count"], sub["mean_fitness_pct"], yerr=sub["std_fitness_pct"],
            label=cat, color=colors[cat], marker=markers[cat], capsize=4, linewidth=2
        )
    ax.set_title("Graph 1: Effect of Sentence Length on Performance (Pop=100, Mut=0.005)")
    ax.set_xlabel("Sentence Length (Words)")
    ax.set_ylabel("Mean Final Best Fitness (%)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "graph1_length.png"), dpi=300)
    plt.close()

    # Graph 2: Effect of Mutation Rate (POP=100, Length=90 & 210)
    df2 = agg_df[(agg_df["population_size"] == 100) & (agg_df["word_count"].isin([90, 210]))]
    fig, ax = plt.subplots(figsize=(8, 5))
    for wc, ls in [(90, "-"), (210, "--")]:
        for cat in ["Pattern-Based", "Random-Patternless"]:
            sub = df2[(df2["word_count"] == wc) & (df2["category"] == cat)].sort_values("mutation_rate")
            ax.errorbar(
                sub["mutation_rate"].astype(str), sub["mean_fitness_pct"], yerr=sub["std_fitness_pct"],
                label=f"{cat} ({wc}w)", color=colors[cat], marker=markers[cat], linestyle=ls, capsize=4
            )
    ax.set_title("Graph 2: Effect of Mutation Rate on Performance (Pop=100)")
    ax.set_xlabel("Mutation Rate")
    ax.set_ylabel("Mean Final Best Fitness (%)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "graph2_mutation_rate.png"), dpi=300)
    plt.close()

    # Graph 3: Effect of Population Size (MUT=0.005, Length=90 & 210)
    df3 = agg_df[(agg_df["mutation_rate"] == 0.005) & (agg_df["word_count"].isin([90, 210]))]
    fig, ax = plt.subplots(figsize=(8, 5))
    for wc, ls in [(90, "-"), (210, "--")]:
        for cat in ["Pattern-Based", "Random-Patternless"]:
            sub = df3[(df3["word_count"] == wc) & (df3["category"] == cat)].sort_values("population_size")
            ax.errorbar(
                sub["population_size"], sub["mean_fitness_pct"], yerr=sub["std_fitness_pct"],
                label=f"{cat} ({wc}w)", color=colors[cat], marker=markers[cat], linestyle=ls, capsize=4
            )
    ax.set_title("Graph 3: Effect of Population Size on Performance (Mut=0.005)")
    ax.set_xlabel("Population Size")
    ax.set_ylabel("Mean Final Best Fitness (%)")
    ax.set_xticks([50, 100, 200])
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "graph3_population_size.png"), dpi=300)
    plt.close()

    # Graph 4: Sentence Length vs. Mutation Rate (Subplots per category, POP=100)
    df4 = agg_df[(agg_df["population_size"] == 100) & (agg_df["word_count"].isin([10, 90, 210, 300]))]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, cat in zip(axes, ["Pattern-Based", "Random-Patternless"]):
        for mut_label, mut_val in MUTATION_RATES.items():
            sub = df4[(df4["category"] == cat) & (df4["mutation_rate"] == mut_val)].sort_values("word_count")
            ax.errorbar(
                sub["word_count"], sub["mean_fitness_pct"], yerr=sub["std_fitness_pct"],
                label=f"{mut_label} ({mut_val})", marker="o", capsize=4
            )
        ax.set_title(f"{cat}")
        ax.set_xlabel("Sentence Length (Words)")
        ax.legend()
    axes[0].set_ylabel("Mean Final Best Fitness (%)")
    fig.suptitle("Graph 4: Sentence Length vs. Mutation Rate (Pop=100)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "graph4_length_vs_mutation.png"), dpi=300)
    plt.close()

    # Graph 5: Population Size vs. Mutation Rate Interaction (Length=90)
    df5 = agg_df[agg_df["word_count"] == 90]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, cat in zip(axes, ["Pattern-Based", "Random-Patternless"]):
        for mut_label, mut_val in MUTATION_RATES.items():
            sub = df5[(df5["category"] == cat) & (df5["mutation_rate"] == mut_val)].sort_values("population_size")
            ax.errorbar(
                sub["population_size"], sub["mean_fitness_pct"], yerr=sub["std_fitness_pct"],
                label=f"{mut_label} ({mut_val})", marker="s", capsize=4
            )
        ax.set_title(f"{cat} (90 Words)")
        ax.set_xlabel("Population Size")
        ax.set_xticks([50, 100, 200])
        ax.legend()
    axes[0].set_ylabel("Mean Final Best Fitness (%)")
    fig.suptitle("Graph 5: Population Size vs. Mutation Rate Interaction")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "graph5_pop_vs_mutation.png"), dpi=300)
    plt.close()

    # Graph 6: Execution Time Analysis (POP=100, MUT=0.005)
    fig, ax = plt.subplots(figsize=(8, 5))
    for cat in ["Pattern-Based", "Random-Patternless"]:
        sub = df1[df1["category"] == cat].sort_values("word_count")
        ax.errorbar(
            sub["word_count"], sub["mean_exec_time_sec"], yerr=sub["std_exec_time_sec"],
            label=cat, color=colors[cat], marker=markers[cat], capsize=4, linewidth=2
        )
    ax.set_title("Graph 6: Execution Time vs. Sentence Length (Pop=100, Mut=0.005)")
    ax.set_xlabel("Sentence Length (Words)")
    ax.set_ylabel("Mean Execution Time (Seconds)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "graph6_exec_time.png"), dpi=300)
    plt.close()
    print(f"Saved all 6 graphs to {OUTPUT_DIR}/")


# ==========================================
# 6. AUTO-POPULATE MARKDOWN REPORT
# ==========================================
def generate_report(datasets_df, agg_df):
    report_path = os.path.join(OUTPUT_DIR, "experiment_report.md")
    baseline = agg_df[(agg_df["population_size"] == 100) & (agg_df["mutation_rate"] == 0.005)]

    with open(report_path, "w") as f:
        f.write("# Experimental Evaluation of String-Evolution Genetic Algorithm\n\n")
        f.write("## 1. Introduction\n")
        f.write("This report evaluates an unmodified string-evolution Genetic Algorithm (GA) using tournament selection (k=3), single-point midpoint crossover, per-character uniform mutation, and 1-individual elitism.\n\n")
        f.write("## 2. Experimental Setup & Test Datasets\n")
        f.write(f"- **Seeds:** `{SEEDS}` (5 independent runs per configuration)\n")
        f.write(f"- **Mutation Rates:** `{MUTATION_RATES}`\n")
        f.write(f"- **Population Sizes:** `{POP_SIZES}`\n")
        f.write(f"- **Max Generations:** `{MAX_GENS}`\n\n")
        f.write(datasets_df.drop(columns=["text"]).to_markdown(index=False) + "\n\n")
        f.write("## 3. Baseline Results (Pop=100, Mut=0.005)\n")
        f.write(baseline[[
            "test_case_id", "category", "word_count", "char_count",
            "mean_fitness_pct", "std_fitness_pct", "mean_generations",
            "convergence_rate_pct", "mean_exec_time_sec"
        ]].to_markdown(index=False) + "\n\n")
        f.write("## 4. Visualizations\n")
        for g in [
            "graph1_length.png", "graph2_mutation_rate.png", "graph3_population_size.png",
            "graph4_length_vs_mutation.png", "graph5_pop_vs_mutation.png", "graph6_exec_time.png"
        ]:
            f.write(f"![{g}]({g})\n\n")
    print(f"Saved auto-populated report to {report_path}")


if __name__ == "__main__":
    ds_df = build_datasets()
    _, agg_df = run_all_experiments(ds_df)
    generate_graphs(agg_df)
    generate_report(ds_df, agg_df)
    print("All experiments complete!")