# Implementation README 💻

We fill in the algorithm in this order.

Follow the order of files mentioned.
And in each file, follow the order of functions mentioned.
After implementation, run the following command under that function to check if your code is correct (your code is correct if it passes the testcases)

After each file, run the file's underneath command to check if the file passes all the testcases

> 💡 Tip: the docstring above each `# ===== YOUR CODE HERE =====` is your spec.
> Quick lookup of all docstrings in one place: `neat/minimal-hints.md`
> Run all commands from this `IMPLEMENTATION/` folder.




---

### 0. `neat/genes.py`

### Read this file first. This contains how genes are implemented in the algorithm.

## 1. `neat/innovation.py`

### `get_connection_innovation` + `new_generation` (tested together)

```bash
../.venv/bin/python -m pytest tests/test_core.py::TestConnectionInnovations -v
```

### `get_split`

```bash
../.venv/bin/python -m pytest tests/test_core.py::TestSplits -v
```

**All tests for this file:**

```bash
../.venv/bin/python -m pytest tests/test_core.py -v
```

---

## 2. `neat/genome.py`

### `would_create_cycle`

```bash
../.venv/bin/python -m pytest tests/test_core.py::TestWouldCreateCycle -v
```

### `activate` (the forward pass)

```bash
../.venv/bin/python -m pytest tests/test_forward.py -v
```

**All tests for this file:**

```bash
../.venv/bin/python -m pytest tests/test_core.py tests/test_forward.py -v
```

---

## 3. `neat/mutation.py` 

### `mutate_weights`

```bash
../.venv/bin/python -m pytest tests/test_mutation.py::TestMutateWeights -v
```

### `mutate_enable_disable`

```bash
../.venv/bin/python -m pytest tests/test_mutation.py::TestEnableDisable -v
```

### `mutate_add_node`

```bash
../.venv/bin/python -m pytest tests/test_mutation.py::TestAddNode -v
```

### `mutate_add_connection`

```bash
../.venv/bin/python -m pytest tests/test_mutation.py::TestAddConnection -v
```

**All tests for this file:**

```bash
../.venv/bin/python -m pytest tests/test_mutation.py -v
```

---

## 4. `neat/crossover.py`

### `crossover`

```bash
../.venv/bin/python -m pytest tests/test_crossover.py -v
```

**All tests for this file:**

```bash
../.venv/bin/python -m pytest tests/test_crossover.py -v
```

---

## 5. `neat/species.py`

### `shared_fitness` 

```bash
../.venv/bin/python -m pytest tests/test_species.py::TestSharedFitness -v
```

### `distance`

```bash
../.venv/bin/python -m pytest tests/test_species.py::TestDistance -v
```

### `speciate`

```bash
../.venv/bin/python -m pytest tests/test_species.py::TestSpeciate -v
```

**All tests for this file:**

```bash
../.venv/bin/python -m pytest tests/test_species.py -v
```

---

## 6. `neat/population.py`

### `cut`

```bash
../.venv/bin/python -m pytest tests/test_population.py::TestCut -v
```

### `remove_stale`

```bash
../.venv/bin/python -m pytest tests/test_population.py::TestRemoveStale -v
```

### `allocate_offspring`

```bash
../.venv/bin/python -m pytest tests/test_population.py::TestAllocate -v
```

### `breed_species`

```bash
../.venv/bin/python -m pytest tests/test_population.py::TestBreed -v
```

### `next_generation`

```bash
../.venv/bin/python -m pytest tests/test_population.py::TestNextGeneration -v
```

**All tests for this file:**

```bash
../.venv/bin/python -m pytest tests/test_population.py -v
```

---

## 🏆 The finish line

Everything done? One last check:

```bash
../.venv/bin/python -m pytest tests -v
```

**All 109 green = NEAT is fully implemented.** 🧠🔥
