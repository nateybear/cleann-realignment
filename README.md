# CleAnn: Clustering and Annealing for CFB Realignment

It's surprisingly difficult to use off-the-shelf clustering algorithms to do something like make new CFB conferences. This packages uses an approach called annealing to create approximately optimal conference realignments. Try it out and see what you get!

## Installation

This package is built around the [`uv`](https://github.com/astral-sh/uv) package manager for Python. Install `uv`, then download this code and load this project's dependencies by running

```
git pull https://github.com/nateybear/cleann-realignment
cd cleann-realignment
uv sync
```

## Usage

This package is a runnable `uv` module. You run it with `uv run -m cleann_realignment <ARGUMENTS>`. Here are all the options, which you can get by using the `--help` flag:

```
uv run -m cleann_realignment --help
usage: cfb_realignment [-h] [--data DATA] [-o OUTPUT] [-k NUM_CONFERENCES] [--min-size MIN_SIZE] [--max-size MAX_SIZE] [--weight-attributes W]
                       [--weight-geographic W] [--weight-rivalry W] [--weight-continuity W] [--school-weight-revenue W] [--school-weight-success W]
                       [--school-weight-talent W] [--school-weight-brand W] [--rounds ROUNDS] [--iterations ITERATIONS] [--temperature TEMPERATURE]
                       [--cooling COOLING] [--avg-stuck-rounds AVG_STUCK_ROUNDS] [--seed SEED]

Realign college football conferences by clustering teams on a weighted distance, then refining with simulated annealing.

options:
  -h, --help            show this help message and exit

input/output:
  --data DATA           team data: .json (name -> record) or .csv with a 'name' column (default: /<PATH_ON_YOUR_COMPUTER>/data.json)
  -o, --output OUTPUT   where to write the realignment as JSON; '-' for stdout (default). Progress logging always goes to stderr.

conference constraints:
  -k, --num-conferences NUM_CONFERENCES
  --min-size MIN_SIZE   min teams per conference
  --max-size MAX_SIZE   max teams per conference

distance weights:
  relative weight of each term in the combined distance; any non-negative numbers, normalized to sum to 1 (only the ratios matter)

  --weight-attributes W
                        (default: 0.25)
  --weight-geographic W
                        (default: 0.4)
  --weight-rivalry W    (default: 0.25)
  --weight-continuity W
                        (default: 0.1)

attribute weights:
  relative weight of each school composite in the 'attributes' distance (normalized like the distance weights)

  --school-weight-revenue W
                        composite of revenue (default: 0.3)
  --school-weight-success W
                        composite of winPct, cfp, natTitles (default: 0.3)
  --school-weight-talent W
                        composite of draftPicks, blueChip (default: 0.2)
  --school-weight-brand W
                        composite of capacity, dmaHouseholds (default: 0.2)

annealing:
  --rounds ROUNDS       annealing rounds
  --iterations ITERATIONS
                        iterations per round
  --temperature TEMPERATURE
                        initial temperature
  --cooling COOLING     per-iteration cooling factor
  --avg-stuck-rounds AVG_STUCK_ROUNDS
                        mean rounds without improvement before a random restart
  --seed SEED           RNG seed
```

**Some controls you may care about**:
- `--weight-XXX`: This controls the contribution of each of these categories to the overall objective function. The categories are school similarity using the "attributes" weight, geographic distance, preserving rivalries, and preserving the pre-existing conferences (by using the "continuity" weight)
- `--school-weight-XXX`: This controls how school similarity is calculated. This is pulled straight from [cfbconferencerealignment.com](https://cfbconferencerealignment.com), where we use combinations of budget, past success, national media brand, etc., to make a similarity metric between schools
- NOTE: for the previous two, you can use any positive number. The easiest thing to do is to rank each of these weights out of 10 as how important it is to you
- `rounds`: Controls the number of annealing rounds that are done overall. You need patience for this, so don't set the annealing rounds too low, but the default will take a while (a few hours)
- `--num-conferences`, `--max-size`, `--min-size`: Control the number of conferences, and the min/max conference size

## Example Output

Here is the command I ran. This puts the most weight on preserving rivalries, then geographic proximity, then having similar schools, then preserving the current conferences:
```
uv run -m cleann_realignment --weight-attributes=4 --weight-rivalry=8 --weight-geographic=5 --weight-continuity=2
```

Output:
```json
{ 
  "score": 0.626403272151947,
  "conferences": {
    "0": [
      "Akron",
      "Ball State",
      "Bowling Green",
      "Buffalo",
      "Central Michigan",
      "Cincinnati",
      "Eastern Michigan",
      "Kent State",
      "Marshall",
      "Miami (OH)",
      "Northern Illinois",
      "Ohio",
      "Toledo",
      "UConn",
      "UMass",
      "Western Michigan"
    ],
    "1": [
      "App State",
      "Charlotte",
      "Coastal Carolina",
      "FIU",
      "Florida Atlantic",
      "Georgia Southern",
      "Georgia State",
      "Jacksonville State",
      "Kennesaw State",
      "Middle Tennessee",
      "South Alabama",
      "South Florida",
      "Troy",
      "UAB",
      "UCF",
      "Western Kentucky"
    ],
    "2": [
      "Arizona State",
      "BYU",
      "Boise State",
      "California",
      "Fresno State",
      "Nevada",
      "Oregon State",
      "Sacramento State",
      "San Diego State",
      "San Jose State",
      "Stanford",
      "UCLA",
      "UNLV",
      "USC",
      "Utah",
      "Washington State"
    ],
    "3": [
      "Illinois",
      "Indiana",
      "Iowa",
      "Maryland",
      "Michigan",
      "Michigan State",
      "Minnesota",
      "Nebraska",
      "Northwestern",
      "Notre Dame",
      "Ohio State",
      "Oregon",
      "Penn State",
      "Purdue",
      "Washington",
      "Wisconsin"
    ],
    "4": [
      "Army",
      "Delaware",
      "East Carolina",
      "James Madison",
      "Navy",
      "Old Dominion",
      "Pittsburgh",
      "Rutgers",
      "Temple",
      "Virginia"
    ],
    "5": [
      "Arkansas State",
      "Baylor",
      "Houston",
      "Louisiana",
      "Louisiana Tech",
      "Louisiana-Monroe",
      "Memphis",
      "North Texas",
      "Rice",
      "SMU",
      "Sam Houston",
      "Southern Miss",
      "TCU",
      "Texas State",
      "Tulane",
      "UTSA"
    ],
    "6": [
      "Air Force",
      "Arizona",
      "Colorado",
      "Colorado State",
      "Hawaii",
      "Kansas",
      "Kansas State",
      "Missouri State",
      "New Mexico",
      "New Mexico State",
      "North Dakota State",
      "Texas Tech",
      "Tulsa",
      "UTEP",
      "Utah State",
      "Wyoming"
    ],
    "7": [
      "Alabama",
      "Arkansas",
      "Auburn",
      "Florida",
      "Georgia",
      "Kentucky",
      "LSU",
      "Mississippi State",
      "Missouri",
      "Oklahoma",
      "Ole Miss",
      "South Carolina",
      "Tennessee",
      "Texas",
      "Texas A&M",
      "Vanderbilt"
    ],
    "8": [
      "Iowa State",
      "Liberty",
      "Louisville",
      "North Carolina",
      "Oklahoma State",
      "Syracuse",
      "Virginia Tech",
      "West Virginia"
    ],
    "9": [
      "Boston College",
      "Clemson",
      "Duke",
      "Florida State",
      "Georgia Tech",
      "Miami (FL)",
      "NC State",
      "Wake Forest"
    ]
  }
}
```

## Technical Details

Look at the code :)

... just kidding. I'll give a brief explanation here.

### Distances

These are just weighted combinations of different things. The key problem is normalization, really. Before taking the weighted combination, you want to scale each measure to be between zero and one. There are two ways to do that: min-max normalization, which preserves cardinality of the measure; and quantile normalization, which preserves the ranking but not the cardinality of the measure. The choice of which to use is a bit of art. See the `distances.py` file for the choices I made.

### Annealing

Typical clustering algorithms have very little control over the structure of the generated clusters, if you get my drift. The most you can generally control is the number of clusters, but you cannot control the number of things in each cluster. Here is where annealing comes in handy. [Annealing](https://en.wikipedia.org/wiki/Simulated_annealing) is a __metaheuristic__ for optimization which takes random moves and hopes that you get a better answer. No really! The key is biasing the randomness of the moves so that better moves are more likely to occur. I start with a random "legal" move (respecting the conference sizes) that is either moving one team between conferences or swapping the conferences of two teams. The probably of drawing the other team/conference is weighted based on how similar they are, so that "better" swaps are more likely. You do this repeatedly with smart stopping rules and you generally get an improvement once in a while. Read the Wikipedia page for more information, but the parameters that control annealing are a bit of magic. They work pretty well as I set them here. The key is to leave the number of iterations fairly high so that the annealing has a good chance of finding a better conference alignment. Beyond that you should read the code and play with the configuration yourself to understand what is going on.

## AI Disclosure

I work on numerical optimization and clustering as part of my PhD. I have been studying metaheuristics like annealing lately as ways to solve combinatorial optimization problems, i.e. problems where it is intractable to enumerate the solution space and exhaustively check for the optimal solution. I wrote most of this code myself, using inline completions in my editor to help speed up my coding time. I **did not** write the ArgParse spec. Those are tedious and I just let Claude do it for me.
