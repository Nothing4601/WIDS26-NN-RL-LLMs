# Week 1 — Python Foundations + Your First Genetic Algorithm 🐍🧬

## Introduction

Welcome to Week 1 of our MarI/O project!

Our goal is to build an AI that learns to play Super Mario through **neuroevolution**: neural networks that get better by evolving, generation after generation. Before we get there, we need two things:

1. Enough Python to write the code ourselves.
2. A feel for how a **genetic algorithm** works.

You don't need to master Python this week. We only cover what the project actually uses.

**Expected time:** 8–10 hours
**Prerequisites:** None. This week assumes you have never written Python before.

---

# Part 0 — Getting Started (~1 hour)

Pick your operating system below. Every command after setup is the same for everyone.

> **WSL is Windows-only.** It runs a real Linux (Ubuntu) inside Windows. Macs don't need it: macOS already has a Linux-like terminal built in.

### 1a. Windows: install WSL + Ubuntu
This is the **only** time you'll touch PowerShell.

1. Click Start, type **PowerShell**, right-click it and choose **Run as administrator**.
2. Run:
   ```bash
   wsl --install
   ```
3. **Restart your computer.**
4. After restarting, an **Ubuntu** window opens (if not, search "Ubuntu" in the Start menu). Wait for it to finish, then choose a **username** and **password**.
   - The password won't show as you type. That's normal. Don't forget it: you'll need it for `sudo`.

From now on, **always use the Ubuntu terminal**, never PowerShell or Command Prompt.

**If something goes wrong:**
- *No Ubuntu after restarting?* Run `wsl --install -d Ubuntu` in the admin PowerShell again.
- *Error mentioning "virtualization"?* Virtualization is turned off in your BIOS. Search "enable virtualization" plus your laptop model, or ask in the group.

### 1b. Mac: open Terminal
Press `Cmd + Space`, type **Terminal**, press Enter. That's your terminal for the whole project.

---

### 2. Install Python and Git

**Windows (inside Ubuntu) / Linux:**
```bash
sudo apt update
sudo apt install -y python3 python3-pip python-is-python3 git
```
(`python-is-python3` lets you type `python` instead of `python3`.)

**Mac:**
```bash
xcode-select --install
```
A popup appears. Click **Install** (this gives you `git`). Then download **Python 3.11 or newer** from [python.org/downloads](https://www.python.org/downloads/) and run the installer. On Mac, type `python3` wherever this README says `python`.

**Check both worked:**
```bash
python --version
git --version
```
You should see a version number for each (e.g. `Python 3.12.3`, `git version 2.43.0`).

### 3. Set up Git (one time)
Tell git who you are (use your own name and email):
```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

### 4. Install VS Code
- Download from [code.visualstudio.com](https://code.visualstudio.com/) and install it. **Windows users:** install it on Windows normally, not inside Ubuntu.
- Open VS Code, go to Extensions (the four-squares icon on the left), and install:
  - **Python** (by Microsoft)
  - **WSL** (by Microsoft), Windows only
- **Mac only:** in VS Code press `Cmd + Shift + P`, type **"shell command"**, and choose **Install 'code' command in PATH**. This makes `code .` work from Terminal.

### 5. GitHub account + login
1. Make a free account at [github.com](https://github.com/signup) if you don't have one. Use the **same email** you gave `git config` above.
2. Install the GitHub CLI (`gh`). It handles logging in so you can `git push`. GitHub doesn't accept your account password for pushing.

   **Windows (Ubuntu) / Linux:**
   ```bash
   sudo apt install -y gh
   ```
   **Mac:** download the installer from [cli.github.com](https://cli.github.com/), or run `brew install gh` if you use Homebrew.

3. Log in:
   ```bash
   gh auth login
   ```
   Answer the questions like this:
   - Where do you use GitHub? → **GitHub.com**
   - Preferred protocol? → **HTTPS**
   - Authenticate Git with your GitHub credentials? → **Yes**
   - How would you like to authenticate? → **Login with a web browser**

   It shows a one-time code. Open [github.com/login/device](https://github.com/login/device) in your browser and enter the code. (On WSL the browser may not open by itself. Just open that link manually.)

### 6. Fork and clone the repo
**Fork** = your own copy of the repo on GitHub, which you can push your work to.
**Clone** = download that copy to your computer.

1. Go to [github.com/suvram-code/WIDS26-NN-RL-LLMs](https://github.com/suvram-code/WIDS26-NN-RL-LLMs) and click **Fork** (top right) → **Create fork**.
2. Clone **your fork** (replace `YOUR-USERNAME` with your GitHub username):
   ```bash
   cd ~
   git clone https://github.com/YOUR-USERNAME/WIDS26-NN-RL-LLMs.git
   cd WIDS26-NN-RL-LLMs/WEEK1
   code .
   ```

VS Code opens on the `WEEK1` folder. On Windows, the bottom-left corner should say **WSL: Ubuntu**. That means you're working inside Linux. ✅

**Windows:** extensions installed on Windows don't carry over into WSL. Open Extensions, find **Python**, and click **Install in WSL: Ubuntu**.

> **Windows:** keep the project inside Ubuntu's home folder (`~`), not in `/mnt/c/...`. It's much faster there.

**Coming back later:** open the Ubuntu app (Windows) or Terminal (Mac), then:
```bash
cd ~/WIDS26-NN-RL-LLMs/WEEK1
code .
```

**Getting new weeks' material later:**
1. Open your fork on GitHub and click **Sync fork** → **Update branch**.
2. Then, in your terminal inside the repo folder:
   ```bash
   git pull
   ```

### 7. Run your first program
In VS Code, create a file `hello.py` containing:
```python
print("hello, world")
```
Open VS Code's terminal (`` Ctrl + ` ``) and run:
```bash
python hello.py
```
If you see `hello, world`, you're set up. 🎉

---

# Part 1 — Python (~4 hours)

**Main resource:** [CS50P — Harvard's Introduction to Programming with Python](https://cs50.harvard.edu/python/2022/) (free).

Each lecture page has a video and written **notes**. The notes are faster: read them, and watch the video only for parts you don't get. **Skip the problem sets.** Instead, keep a Python file open and type out the examples as you go. Running code yourself is how it sticks.

Only these lectures, and only these topics:

| Lecture | Focus on | Skip |
|---|---|---|
| [Lecture 0 — Functions, Variables](https://cs50.harvard.edu/python/2022/weeks/0/) | `print`, variables, `str` / `int` / `float`, f-strings, **defining functions**, `return` | `input` details, string methods beyond the basics |
| [Lecture 1 — Conditionals](https://cs50.harvard.edu/python/2022/weeks/1/) | `if` / `elif` / `else`, `and` / `or`, comparisons | `match` |
| [Lecture 2 — Loops](https://cs50.harvard.edu/python/2022/weeks/2/) ⭐ | `for`, `while`, `range`, **lists**, **dictionaries**, looping over them | — this is the most important one |
| [Lecture 4 — Libraries](https://cs50.harvard.edu/python/2022/weeks/4/) | `import` and **the `random` module** only (first part of the lecture) | everything after `random` (`statistics`, `sys`, packages, APIs) |

### Two extra things you'll need

**Strings as sequences.** Indexing (`s[0]`), slicing (`s[:5]`, `s[5:]`), and building a string in a loop:
```python
s = "HELLO WORLD"
s[0]        # 'H'
s[:5]       # 'HELLO'
s[6:]       # 'WORLD'

new = ""
for c in s:
    new = new + c
```

**The `random` functions.** Try each in the terminal. Type `python` to open the Python shell, and `exit()` to leave it:
```python
import random
random.random()                    # float between 0 and 1
random.choice("ABC")               # one random character
random.sample([1, 2, 3, 4, 5], 3)  # 3 different random items
```

### Skip for now
Exceptions, classes, files, tests. Classes come in Week 2 when we build neural network genomes.

---

# Part 2 — What Is a Genetic Algorithm? (~1 hour)

A genetic algorithm solves a problem the way evolution does: by **trying lots of guesses, keeping the better ones, and mixing them**.

| Term | Meaning |
|---|---|
| **Individual** | one guess at the answer |
| **Population** | a group of guesses (e.g. 100) |
| **Fitness** | a score: how good a guess is |
| **Selection** | better guesses are more likely to become parents |
| **Crossover** | a child is made by combining two parents |
| **Mutation** | small random changes to the child |
| **Generation** | one round of: score → select → crossover → mutate |

**Read:** [Stanford — Genetic Algorithms overview](https://cs.stanford.edu/people/eroberts/courses/soco/projects/genetic-algorithms/algo.html)

**Watch:** [SethBling — MarI/O](https://www.youtube.com/watch?v=qv6UVOQ0F44). This is where we're heading. Each "individual" there is a neural network, and its fitness is how far Mario gets.

✅ Before moving on, you should be able to explain in your own words how generation 2 is made from generation 1.

---

# Part 3 — Assignment: Evolve "HELLO WORLD" (~3–4 hours)

You'll write a genetic algorithm that starts with **random gibberish strings** and evolves them into `"HELLO WORLD"`.

```text
Gen 0:   XKQPA ZMWTB   (1/11)
Gen 15:  HELQO WBRLD   (8/11)
Gen 80:  HELLO WORLD   (11/11)
Done!
```

The program is never told how to spell it. It only gets a score, and evolution finds the answer.

## How it works

1. **Population:** make 100 random strings of 11 characters (A–Z and space).
2. **Fitness:** count how many characters match `HELLO WORLD` in the right position.
3. **Selection (tournament):** pick 3 random strings, and the fittest becomes a parent.
4. **Crossover:** child = first half of parent 1 + second half of parent 2.
5. **Mutation:** each character has a 1% chance of being replaced with a random one.
6. **Elitism:** the best string is copied straight into the next generation, so we never lose it.
7. **Repeat** until a string scores 11/11.

## What to do

Open **`hello_ga.py`**. It contains 6 functions with empty bodies (`# TODO`). Each one has:
- a plain-English description of what it should do,
- an example input and output,
- a hint about which Python feature to use.

Work in this order, **one function at a time**:

| # | Function | You'll use |
|---|---|---|
| 1 | `random_string()` | loop, `random.choice` |
| 2 | `fitness(s)` | loop over indexes, `if` |
| 3 | `pick_parent(population)` | `random.sample`, comparing fitness |
| 4 | `crossover(a, b)` | slicing |
| 5 | `mutate(s)` | loop, `random.random()`, building a new string |
| 6 | `main()` | everything above, put together |

After writing each function, run:
```bash
python hello_ga.py
```
The tests at the bottom check your functions in order. When one prints `OK`, move to the next. If you see an `AssertionError`, read the message: it tells you which function is wrong.

When all tests pass, **uncomment `main()`** at the very bottom (delete the `#` in front of it) and run it again. Watch it evolve! 🎉

## Rules
- Write the code yourself. Don't copy a genetic algorithm from the internet or ask an AI to write it.
- Stuck for more than 20 minutes on one function? Ask in the group.
- Use [Python Tutor](https://pythontutor.com/) to step through your code line by line if you can't see what's wrong.

## Submit
Put these in your `WEEK1` folder:
1. Your completed `hello_ga.py`.
2. A screenshot of a run reaching `HELLO WORLD`, saved as `run.png`. (Windows: `Win + Shift + S` takes a screenshot. Save it, then drag the file from File Explorer into the `WEEK1` folder in VS Code's sidebar.)
3. A file `answers.md` (create it in VS Code) with a few sentences: **what happens with `MUTATION_RATE = 0`? With `0.5`? Why?**

Then push them to your fork:
```bash
git add .
git commit -m "Week 1 submission"
git push
```
Open your fork on GitHub to check the files are there, then send the link to your fork to your mentor.

## Bonus (optional)
1. Change `TARGET` to a longer sentence. How many generations now?
2. Try `POP_SIZE` = 10, 100 and 1000. What changes?
3. Remove the elitism line. Does the best fitness ever go *down*? Why?

---

# Suggested Schedule

| Session | What to do | Time |
|---|---|---|
| 1 | Setup + Lectures 0 and 1 | ~2 h |
| 2 | Lecture 2 + strings + `random` (Lecture 4) | ~2.5 h |
| 3 | Genetic algorithm concepts + functions 1–3 | ~2 h |
| 4 | Functions 4–6, experiments, submit | ~2 h |

---

# If You Get Stuck

| Resource | Use it for |
|---|---|
| [Python Tutor](https://pythontutor.com/) | seeing what your code does step by step |
| [Programiz Python](https://www.programiz.com/python-programming) | quick explanation of one topic |
| [Official Python Tutorial](https://docs.python.org/3/tutorial/) | reference |

---

**Next week:** the "guesses" stop being strings and become **neural networks**, and we'll learn NEAT, the algorithm behind MarI/O. The loop you write this week is the same one we'll use there.