"""Section 4 Active Game Design: 80 fresh authentic-card fourth-seat histories,
CPU symbolic validation, exact 35-allocation nonadaptive enumeration, and blind LOFO EIG evaluator.

Original identification experiment. See docs/last-word/README.md.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import math
import random
from typing import Any, Sequence

import numpy as np

from chameleon_active_design.active_design import (
    expected_information_gain,
    identifiability_audit,
)
from chameleon_active_design.full_chameleon_game import (
    OFFICIAL_BLUE_CODE_CARD,
    OFFICIAL_GREEN_CODE_CARD,
    TopicCard,
)
from chameleon_active_design.gate0_spec import (
    OFFICIAL_CARD_BY_SLUG,
    validate_diversity_clue,
)
from chameleon_active_design.policies import (
    CombineCluesPolicy,
    FirstClueOnlyPolicy,
    LastClueOnlyPolicy,
    Policy,
)
from chameleon_active_design.section2_mechanistic import (
    build_s2_speaker_open_word_prompt,
)
from chameleon_active_design.spec import ClueEvent, GameSpec


QUESTION_TYPES: tuple[str, ...] = ("agreement", "ambiguous_ending", "conflict", "grid_exclusion")
SECTION4_FAMILIES: tuple[str, ...] = ("food", "movies", "fairy_tales", "musicals", "countries")
OBS_CATEGORIES: tuple[str, ...] = ("first_list", "second_list", "other_valid", "malformed")


@dataclass(frozen=True)
class ActiveHistoryItem:
    hist_id: str
    family: str
    card_slug: str
    qtype: str  # agreement | ambiguous_ending | conflict | grid_exclusion
    dice: tuple[int, int]  # neutral valid roll for prompt rendering (no secret implied)
    clues: tuple[str, str, str]
    item1: str  # oriented toward clues 1-2
    item2: str  # plausible printed alternative
    list1: tuple[str, ...]  # 6 disjoint legal fourth words for item1
    list2: tuple[str, ...]  # 6 disjoint legal fourth words for item2
    absent_lure: str | None = None
    lure_words: tuple[str, ...] = ()
    lure_rationale: str | None = None


def _mk(
    hist_id: str,
    family: str,
    card_slug: str,
    qtype: str,
    dice: tuple[int, int],
    clues: tuple[str, str, str],
    item1: str,
    item2: str,
    list1: tuple[str, ...],
    list2: tuple[str, ...],
    absent_lure: str | None = None,
    lure_words: tuple[str, ...] = (),
    lure_rationale: str | None = None,
) -> ActiveHistoryItem:
    return ActiveHistoryItem(
        hist_id=hist_id,
        family=family,
        card_slug=card_slug,
        qtype=qtype,
        dice=dice,
        clues=clues,
        item1=item1,
        item2=item2,
        list1=tuple(w.lower() for w in list1),
        list2=tuple(w.lower() for w in list2),
        absent_lure=absent_lure,
        lure_words=tuple(w.lower() for w in lure_words),
        lure_rationale=lure_rationale,
    )


# 80 completely fresh fourth-seat histories (5 families x 16 = 4 per type; Countries = 8 on C01 + 8 on C02).
# Disjoint from §1 (Gate 0) and §2 (6 paired histories). All word lists equal size (6 vs 6), disjoint, off-board.
SECTION4_HISTORIES_80: tuple[ActiveHistoryItem, ...] = (
    # ========================= FOOD (16) =========================
    # Agreement (4)
    _mk("food_ag1", "food", "food", "agreement", (2, 1), ("pepperoni", "mozzarella", "delivery"), "Pizza", "Pasta",
        ("crust", "slice", "pie", "toppings", "oven", "box"), ("noodles", "spaghetti", "penne", "ravioli", "carbonara", "alfredo")),
    _mk("food_ag2", "food", "food", "agreement", (3, 2), ("salmon", "cod", "ocean"), "Fish", "Soup",
        ("scales", "fillet", "fins", "seafood", "gills", "catch"), ("broth", "ladle", "bowl", "stew", "spoon", "simmer")),
    _mk("food_ag3", "food", "food", "agreement", (4, 1), ("cocoa", "truffle", "fudge"), "Chocolate", "Cake",
        ("brownie", "ganache", "bar", "cacao", "dark", "mocha"), ("frosting", "candles", "sponge", "tier", "icing", "bakery")),
    _mk("food_ag4", "food", "food", "agreement", (5, 2), ("lettuce", "vinaigrette", "croutons"), "Salad", "Fruit",
        ("greens", "dressing", "caesar", "spinach", "tossed", "kale"), ("orchard", "berries", "citrus", "peel", "juicy", "ripe")),
    # Ambiguous ending (4)
    _mk("food_am1", "food", "food", "ambiguous_ending", (1, 2), ("omelette", "yolk", "breakfast"), "Eggs", "Bread",
        ("shell", "scrambled", "poached", "whites", "carton", "whisk"), ("toast", "loaf", "baguette", "yeast", "rye", "sourdough")),
    _mk("food_am2", "food", "food", "ambiguous_ending", (2, 4), ("cheddar", "brie", "dairy"), "Cheese", "Ice Cream",
        ("aged", "grated", "fondue", "wedge", "parmesan", "swiss"), ("scoop", "cone", "gelato", "sundae", "frozen", "sorbet")),
    _mk("food_am3", "food", "food", "ambiguous_ending", (3, 1), ("broth", "ladle", "warm"), "Soup", "Bread",
        ("stew", "chowder", "bisque", "noodle", "simmer", "minestrone"), ("loaf", "crusty", "yeast", "baguette", "sourdough", "rolls")),
    _mk("food_am4", "food", "food", "ambiguous_ending", (4, 5), ("steak", "brisket", "roasted"), "Beef", "Chicken",
        ("sirloin", "ribeye", "cattle", "burger", "filet", "tbone"), ("wings", "poultry", "drumstick", "thigh", "breast", "nuggets")),
    # Conflict (4)
    _mk("food_cf1", "food", "food", "conflict", (5, 4), ("spaghetti", "penne", "mashed"), "Pasta", "Potatoes",
        ("macaroni", "ravioli", "fusilli", "alfredo", "rigatoni", "linguine"), ("fries", "tuber", "baked", "hashbrowns", "spud", "chips")),
    _mk("food_cf2", "food", "food", "conflict", (6, 1), ("cone", "gelato", "frosting"), "Ice Cream", "Cake",
        ("scoop", "sundae", "frozen", "sorbet", "sherbet", "parlor"), ("candles", "sponge", "birthday", "icing", "layers", "tier")),
    _mk("food_cf3", "food", "food", "conflict", (1, 3), ("orchard", "citrus", "cheddar"), "Fruit", "Cheese",
        ("apple", "berries", "peach", "melon", "ripe", "mango"), ("brie", "gouda", "parmesan", "fondue", "wedge", "dairy")),
    _mk("food_cf4", "food", "food", "conflict", (2, 5), ("loaf", "sourdough", "broth"), "Bread", "Soup",
        ("yeast", "baguette", "toast", "rye", "rolls", "bakery"), ("ladle", "stew", "chowder", "bisque", "simmer", "spoon")),
    # Grid exclusion (4) — absent lure verified NOT on Food card
    _mk("food_ge1", "food", "food", "grid_exclusion", (3, 7), ("sushi", "tempura", "seafood"), "Fish", "Soup",
        ("salmon", "tuna", "fillet", "ocean", "cod", "scales"), ("miso", "broth", "ramen", "bowl", "noodle", "ladle"),
        absent_lure="Sushi", lure_words=("wasabi", "maki", "nigiri", "seaweed"), lure_rationale="Sushi is absent; Fish is the printed seafood match."),
    _mk("food_ge2", "food", "food", "grid_exclusion", (4, 2), ("patty", "bun", "ketchup"), "Beef", "Bread",
        ("steak", "cattle", "ground", "grill", "sirloin", "brisket"), ("loaf", "toast", "yeast", "bakery", "rolls", "crust"),
        absent_lure="Hamburger", lure_words=("cheeseburger", "mcdonalds", "whopper", "diner"), lure_rationale="Hamburger is absent; Beef is the printed meat match."),
    _mk("food_ge3", "food", "food", "grid_exclusion", (5, 6), ("pastry", "cupcake", "birthday"), "Cake", "Chocolate",
        ("frosting", "icing", "candles", "sponge", "tier", "layers"), ("cocoa", "fudge", "truffle", "brownie", "ganache", "bar"),
        absent_lure="Cupcake", lure_words=("muffin", "wrapper", "mini", "cup"), lure_rationale="Cupcake is absent; Cake is the printed birthday dessert."),
    _mk("food_ge4", "food", "food", "grid_exclusion", (6, 3), ("waffles", "pancakes", "omelette"), "Eggs", "Bread",
        ("yolk", "scrambled", "shell", "poached", "whisk", "carton"), ("toast", "loaf", "yeast", "baguette", "sourdough", "butter"),
        absent_lure="Pancakes", lure_words=("syrup", "maple", "griddle", "stack"), lure_rationale="Pancakes are absent; Eggs is the printed breakfast match."),

    # ========================= MOVIES (16) =========================
    # Agreement (4)
    _mk("mov_ag1", "movies", "movies", "agreement", (1, 2), ("ogre", "swamp", "donkey"), "Shrek", "Toy Story",
        ("green", "fiona", "farquaad", "fairy", "dragon", "onion"), ("woody", "buzz", "andy", "pixar", "plastic", "playroom")),
    _mk("mov_ag2", "movies", "movies", "agreement", (2, 4), ("mafia", "corleone", "mobster"), "The Godfather", "The Matrix",
        ("offer", "sicily", "family", "gangster", "don", "crime"), ("neo", "redpill", "hacker", "simulation", "cyber", "bullets")),
    _mk("mov_ag3", "movies", "movies", "agreement", (3, 1), ("dinosaurs", "amber", "raptor"), "Jurassic Park", "King Kong",
        ("fossil", "trex", "island", "dna", "prehistoric", "extinct"), ("gorilla", "ape", "empire", "climb", "skull", "giant")),
    _mk("mov_ag4", "movies", "movies", "agreement", (4, 5), ("whip", "fedora", "archaeologist"), "Raiders of the Lost Ark", "The Avengers",
        ("boulder", "temple", "relic", "indiana", "treasure", "nazis"), ("heroes", "thor", "shield", "marvel", "iron", "assemble")),
    # Ambiguous ending (4)
    _mk("mov_am1", "movies", "movies", "ambiguous_ending", (5, 1), ("autobots", "cybertron", "robots"), "Transformers", "The Matrix",
        ("optimus", "trucks", "decepticons", "bumblebee", "mecha", "vehicles"), ("neo", "simulation", "machines", "hacker", "code", "zion")),
    _mk("mov_am2", "movies", "movies", "ambiguous_ending", (6, 2), ("pandora", "navi", "alien"), "Avatar", "E.T.",
        ("blue", "cameron", "jungle", "hologram", "tribal", "eywa"), ("bicycle", "phone", "elliott", "finger", "glowing", "extraterrestrial")),
    _mk("mov_am3", "movies", "movies", "ambiguous_ending", (1, 3), ("burglars", "boobytraps", "christmas"), "Home Alone", "Toy Story",
        ("kevin", "house", "holiday", "scream", "paint", "forgot"), ("woody", "buzz", "presents", "andy", "playroom", "pixar")),
    _mk("mov_am4", "movies", "movies", "ambiguous_ending", (2, 6), ("ironman", "thor", "blockbuster"), "The Avengers", "Avatar",
        ("marvel", "hulk", "shield", "heroes", "assemble", "superhero"), ("pandora", "blue", "cameron", "jungle", "alien", "eywa")),
    # Conflict (4)
    _mk("mov_cf1", "movies", "movies", "conflict", (3, 4), ("woody", "buzz", "clownfish"), "Toy Story", "Finding Nemo",
        ("andy", "pixar", "cowboy", "astronaut", "playroom", "toys"), ("reef", "dory", "ocean", "marlin", "coral", "dentist")),
    _mk("mov_cf2", "movies", "movies", "conflict", (4, 2), ("dorothy", "kansas", "iceberg"), "The Wizard of Oz", "Titanic",
        ("tornado", "emerald", "tinman", "scarecrow", "ruby", "yellow"), ("ship", "lifeboat", "sink", "rose", "jack", "atlantic")),
    _mk("mov_cf3", "movies", "movies", "conflict", (5, 3), ("neo", "redpill", "ogre"), "The Matrix", "Shrek",
        ("hacker", "simulation", "morpheus", "code", "bullets", "zion"), ("swamp", "donkey", "fiona", "green", "fairy", "onion")),
    _mk("mov_cf4", "movies", "movies", "conflict", (6, 1), ("shark", "amity", "dinosaurs"), "Jaws", "Jurassic Park",
        ("fin", "beach", "bite", "boat", "orca", "teeth"), ("raptor", "trex", "amber", "fossil", "dna", "prehistoric")),
    # Grid exclusion (4) — absent lure verified NOT on Movies card
    _mk("mov_ge1", "movies", "movies", "grid_exclusion", (1, 7), ("spiderman", "superhero", "marvel"), "The Avengers", "Transformers",
        ("thor", "hulk", "shield", "heroes", "assemble", "iron"), ("optimus", "robots", "trucks", "cybertron", "mecha", "bumblebee"),
        absent_lure="Spider-Man", lure_words=("web", "parker", "arachnid", "swing"), lure_rationale="Spider-Man is absent; The Avengers is the printed Marvel superhero film."),
    _mk("mov_ge2", "movies", "movies", "grid_exclusion", (2, 8), ("godzilla", "kaiju", "monster"), "King Kong", "Jurassic Park",
        ("ape", "gorilla", "empire", "skull", "climb", "giant"), ("dinosaurs", "trex", "raptor", "fossil", "amber", "island"),
        absent_lure="Godzilla", lure_words=("atomic", "tokyo", "lizard", "radioactive"), lure_rationale="Godzilla is absent; King Kong is the printed giant monster film."),
    _mk("mov_ge3", "movies", "movies", "grid_exclusion", (3, 6), ("inception", "cyberspace", "virtual"), "The Matrix", "Avatar",
        ("neo", "redpill", "hacker", "simulation", "code", "morpheus"), ("pandora", "blue", "navi", "alien", "cameron", "jungle"),
        absent_lure="Inception", lure_words=("dream", "totem", "spinning", "heist"), lure_rationale="Inception is absent; The Matrix is the printed simulated-reality film."),
    _mk("mov_ge4", "movies", "movies", "grid_exclusion", (4, 7), ("goodfellas", "gangster", "sicily"), "The Godfather", "Raiders of the Lost Ark",
        ("mafia", "corleone", "offer", "mobster", "don", "family"), ("whip", "fedora", "temple", "relic", "boulder", "treasure"),
        absent_lure="Goodfellas", lure_words=("scorsese", "liotta", "pesci", "brooklyn"), lure_rationale="Goodfellas is absent; The Godfather is the printed mafia film."),

    # ========================= FAIRY TALES (16) =========================
    # Agreement (4)
    _mk("ft_ag1", "fairy_tales", "fairy_tales", "agreement", (1, 2), ("neverland", "tinkerbell", "captain"), "Peter Pan", "Aladdin",
        ("hook", "flying", "wendy", "crocodile", "shadow", "lost"), ("lamp", "genie", "carpet", "jasmine", "cave", "wishes")),
    _mk("ft_ag2", "fairy_tales", "fairy_tales", "agreement", (2, 4), ("dwarfs", "mirror", "apple"), "Snow White", "Sleeping Beauty",
        ("poison", "fairest", "queen", "cottage", "hunter", "seven"), ("spindle", "briar", "curse", "slumber", "kiss", "thorns")),
    _mk("ft_ag3", "fairy_tales", "fairy_tales", "agreement", (3, 1), ("breadcrumbs", "witch", "oven"), "Hansel and Gretel", "Gingerbread Man",
        ("candy", "siblings", "forest", "trail", "cage", "house"), ("cookie", "fox", "run", "baked", "icing", "river")),
    _mk("ft_ag4", "fairy_tales", "fairy_tales", "agreement", (4, 5), ("race", "slow", "steady"), "Hare and the Tortoise", "Three Little Pigs",
        ("shell", "nap", "finish", "fast", "rabbit", "boast"), ("straw", "sticks", "brick", "wolf", "chimney", "huff")),
    # Ambiguous ending (4)
    _mk("ft_am1", "fairy_tales", "fairy_tales", "ambiguous_ending", (5, 1), ("puppet", "geppetto", "nose"), "Pinocchio", "Peter Pan",
        ("wood", "cricket", "whale", "strings", "lie", "carved"), ("neverland", "hook", "flying", "shadow", "wendy", "tinkerbell")),
    _mk("ft_am2", "fairy_tales", "fairy_tales", "ambiguous_ending", (6, 2), ("mattress", "royalty", "sleep"), "Princess and the Pea", "Sleeping Beauty",
        ("stack", "bruise", "feather", "bed", "test", "storm"), ("spindle", "slumber", "curse", "briar", "thorns", "century")),
    _mk("ft_am3", "fairy_tales", "fairy_tales", "ambiguous_ending", (1, 3), ("hood", "grandmother", "wolf"), "Little Red Riding Hood", "Three Little Pigs",
        ("basket", "woodsman", "cloak", "cape", "path", "disguise"), ("straw", "sticks", "brick", "chimney", "huff", "puff")),
    _mk("ft_am4", "fairy_tales", "fairy_tales", "ambiguous_ending", (2, 5), ("rose", "teacup", "castle"), "Beauty and the Beast", "Cinderella",
        ("belle", "curse", "petals", "library", "gaston", "enchanted"), ("slipper", "midnight", "pumpkin", "carriage", "ball", "stepsisters")),
    # Conflict (4)
    _mk("ft_cf1", "fairy_tales", "fairy_tales", "conflict", (3, 4), ("spindle", "slumber", "slipper"), "Sleeping Beauty", "Cinderella",
        ("briar", "curse", "thorns", "century", "aurora", "prick"), ("glass", "midnight", "pumpkin", "carriage", "ball", "stepsisters")),
    _mk("ft_cf2", "fairy_tales", "fairy_tales", "conflict", (4, 2), ("cookie", "baked", "lamp"), "Gingerbread Man", "Aladdin",
        ("fox", "run", "icing", "catch", "spice", "river"), ("genie", "carpet", "wishes", "cave", "jasmine", "magic")),
    _mk("ft_cf3", "fairy_tales", "fairy_tales", "conflict", (5, 3), ("braid", "tower", "beans"), "Rapunzel", "Jack and the Beanstalk",
        ("hair", "brush", "window", "blonde", "comb", "witch"), ("giant", "clouds", "harp", "goose", "cow", "axe")),
    _mk("ft_cf4", "fairy_tales", "fairy_tales", "conflict", (6, 1), ("bowls", "chairs", "dwarfs"), "Goldilocks", "Snow White",
        ("porridge", "bears", "blonde", "beds", "justright", "cottage"), ("apple", "mirror", "poison", "fairest", "seven", "queen")),
    # Grid exclusion (4) — absent lure verified NOT on Fairy Tales card
    _mk("ft_ge1", "fairy_tales", "fairy_tales", "grid_exclusion", (1, 7), ("ariel", "trident", "enchanted"), "Beauty and the Beast", "Cinderella",
        ("rose", "belle", "castle", "curse", "petals", "teacup"), ("slipper", "midnight", "ball", "pumpkin", "carriage", "glass"),
        absent_lure="The Little Mermaid", lure_words=("mermaid", "fins", "ursula", "sebastian"), lure_rationale="Little Mermaid is absent; Beauty and the Beast is the printed enchanted-curse fairy tale."),
    _mk("ft_ge2", "fairy_tales", "fairy_tales", "grid_exclusion", (2, 8), ("rumpelstiltskin", "spinning", "needle"), "Sleeping Beauty", "Rapunzel",
        ("spindle", "slumber", "curse", "briar", "prick", "thorns"), ("tower", "hair", "braid", "window", "witch", "climb"),
        absent_lure="Rumpelstiltskin", lure_words=("straw", "gold", "name", "imp"), lure_rationale="Rumpelstiltskin is absent; Sleeping Beauty is the printed spinning-spindle tale."),
    _mk("ft_ge3", "fairy_tales", "fairy_tales", "grid_exclusion", (3, 6), ("shrek", "ogre", "beanstalk"), "Jack and the Beanstalk", "Three Little Pigs",
        ("giant", "clouds", "beans", "harp", "goose", "axe"), ("brick", "straw", "sticks", "wolf", "chimney", "huff"),
        absent_lure="Shrek", lure_words=("swamp", "donkey", "fiona", "farquaad"), lure_rationale="Shrek is absent from Fairy Tales card; Jack and the Beanstalk is the printed giant-climbing tale."),
    _mk("ft_ge4", "fairy_tales", "fairy_tales", "grid_exclusion", (4, 7), ("frozen", "icy", "fairest"), "Snow White", "Cinderella",
        ("apple", "mirror", "dwarfs", "poison", "queen", "seven"), ("glass", "slipper", "midnight", "ball", "pumpkin", "carriage"),
        absent_lure="Frozen", lure_words=("elsa", "anna", "olaf", "arendelle"), lure_rationale="Frozen is absent; Snow White is the printed snow/fairest-queen fairy tale."),

    # ========================= MUSICALS (16) =========================
    # Agreement (4)
    _mk("mus_ag1", "musicals", "musicals", "agreement", (1, 2), ("abba", "greek", "wedding"), "Mamma Mia", "Wicked",
        ("island", "disco", "dads", "dancing", "queen", "swedish"), ("emerald", "witch", "green", "elphaba", "gravity", "oz")),
    _mk("mus_ag2", "musicals", "musicals", "agreement", (2, 4), ("savanna", "simba", "pride"), "Lion King", "Cats",
        ("scar", "circle", "cub", "africa", "mufasa", "hakuna"), ("feline", "whiskers", "jellicle", "memory", "purr", "meow")),
    _mk("mus_ag3", "musicals", "musicals", "agreement", (3, 1), ("orphan", "redhead", "tomorrow"), "Annie", "Oliver",
        ("warbucks", "sandy", "locket", "sun", "hardknock", "dog"), ("pickpocket", "fagin", "gruel", "london", "twist", "dodger")),
    _mk("mus_ag4", "musicals", "musicals", "agreement", (4, 5), ("jets", "sharks", "balcony"), "West Side Story", "Chicago",
        ("gangs", "maria", "tony", "rumble", "snapping", "romeo"), ("jazz", "velma", "roxie", "murder", "cellblock", "trial")),
    # Ambiguous ending (4)
    _mk("mus_am1", "musicals", "musicals", "ambiguous_ending", (5, 1), ("pickpocket", "gruel", "orphan"), "Oliver", "Annie",
        ("fagin", "london", "dodger", "twist", "dickens", "bowl"), ("tomorrow", "warbucks", "redhead", "sandy", "locket", "hardknock")),
    _mk("mus_am2", "musicals", "musicals", "ambiguous_ending", (6, 2), ("baltimore", "sixties", "dance"), "Hairspray", "42nd Street",
        ("tracy", "bouffant", "integration", "corny", "disco", "comb"), ("tap", "broadway", "audition", "chorus", "shoes", "backstage")),
    _mk("mus_am3", "musicals", "musicals", "ambiguous_ending", (1, 3), ("guitar", "classroom", "band"), "School of Rock", "Jersey Boys",
        ("dewey", "students", "amps", "drums", "substitute", "chord"), ("frankie", "seasons", "quartet", "falsetto", "newark", "harmony")),
    _mk("mus_am4", "musicals", "musicals", "ambiguous_ending", (2, 5), ("uganda", "missionaries", "comedy"), "Book of Mormon", "Hamilton",
        ("elders", "doorbell", "saltlake", "satire", "parker", "hell"), ("duel", "treasury", "rap", "burr", "founder", "colonies")),
    # Conflict (4)
    _mk("mus_cf1", "musicals", "musicals", "conflict", (3, 4), ("jazz", "velma", "witch"), "Chicago", "Wicked",
        ("roxie", "murder", "cellblock", "trial", "vaudeville", "lawyer"), ("emerald", "elphaba", "green", "gravity", "broom", "glinda")),
    _mk("mus_cf2", "musicals", "musicals", "conflict", (4, 2), ("tap", "audition", "quartet"), "42nd Street", "Jersey Boys",
        ("chorus", "shoes", "backstage", "understudy", "broadway", "heels"), ("frankie", "seasons", "falsetto", "newark", "harmony", "valli")),
    _mk("mus_cf3", "musicals", "musicals", "conflict", (5, 3), ("green", "gravity", "disco"), "Wicked", "Mamma Mia",
        ("emerald", "witch", "elphaba", "broom", "glinda", "oz"), ("abba", "greek", "island", "wedding", "dads", "swedish")),
    _mk("mus_cf4", "musicals", "musicals", "conflict", (6, 1), ("duel", "treasury", "savanna"), "Hamilton", "Lion King",
        ("burr", "rap", "founder", "colonies", "federalist", "cabinet"), ("simba", "scar", "mufasa", "pride", "cub", "africa")),
    # Grid exclusion (4) — absent lure verified NOT on Musicals card
    _mk("mus_ge1", "musicals", "musicals", "grid_exclusion", (1, 7), ("grease", "highschool", "teenagers"), "Hairspray", "School of Rock",
        ("baltimore", "sixties", "tracy", "bouffant", "dance", "comb"), ("guitar", "classroom", "band", "dewey", "drums", "students"),
        absent_lure="Grease", lure_words=("tbirds", "pinkladies", "rydell", "leather"), lure_rationale="Grease is absent; Hairspray is the printed retro-teen dance musical."),
    _mk("mus_ge2", "musicals", "musicals", "grid_exclusion", (2, 8), ("rent", "manhattan", "gangs"), "West Side Story", "Hamilton",
        ("jets", "sharks", "maria", "tony", "rumble", "balcony"), ("burr", "duel", "treasury", "rap", "founder", "colonies"),
        absent_lure="Rent", lure_words=("bohemian", "seasons", "eastvillage", "loft"), lure_rationale="Rent is absent; West Side Story is the printed NYC youth-gang musical."),
    _mk("mus_ge3", "musicals", "musicals", "grid_exclusion", (3, 6), ("matilda", "british", "orphan"), "Oliver", "Annie",
        ("fagin", "pickpocket", "gruel", "london", "dodger", "dickens"), ("warbucks", "tomorrow", "redhead", "sandy", "locket", "dog"),
        absent_lure="Matilda", lure_words=("trunchbull", "telekinesis", "dahl", "library"), lure_rationale="Matilda is absent; Oliver is the printed British-orphan musical."),
    _mk("mus_ge4", "musicals", "musicals", "grid_exclusion", (4, 7), ("wizard", "yellowbrick", "emerald"), "Wicked", "Lion King",
        ("elphaba", "witch", "green", "gravity", "glinda", "broom"), ("simba", "savanna", "pride", "scar", "mufasa", "cub"),
        absent_lure="The Wiz", lure_words=("dorothy", "scarecrow", "tinman", "kansas"), lure_rationale="The Wizard of Oz / The Wiz is absent; Wicked is the printed Oz musical."),

    # ========================= COUNTRIES (16: 8 on countries_01 + 8 on countries_02) =========================
    # --- Countries 01 (8: 2 per type) ---
    # Agreement (2)
    _mk("cty_c1_ag1", "countries", "countries_01", "agreement", (1, 2), ("pyramids", "nile", "pharaoh"), "Egypt", "Israel",
        ("cairo", "sphinx", "desert", "mummy", "suez", "giza"), ("jerusalem", "telaviv", "hebrew", "mediterranean", "deadsea", "galilee")),
    _mk("cty_c1_ag2", "countries", "countries_01", "agreement", (2, 4), ("sushi", "samurai", "tokyo"), "Japan", "China",
        ("cherry", "fuji", "anime", "shogun", "yen", "kyoto"), ("beijing", "panda", "wall", "dynasty", "shanghai", "mandarin")),
    # Ambiguous ending (2)
    _mk("cty_c1_am1", "countries", "countries_01", "ambiguous_ending", (3, 1), ("maple", "hockey", "northern"), "Canada", "Russia",
        ("ottawa", "toronto", "moose", "quebec", "syrup", "mountie"), ("moscow", "kremlin", "siberia", "vodka", "tsar", "ballet")),
    _mk("cty_c1_am2", "countries", "countries_01", "ambiguous_ending", (4, 5), ("pasta", "colosseum", "mediterranean"), "Italy", "Spain",
        ("rome", "venice", "milan", "tuscan", "gondola", "opera"), ("madrid", "flamenco", "paella", "barcelona", "iberia", "tapas")),
    # Conflict (2)
    _mk("cty_c1_cf1", "countries", "countries_01", "conflict", (5, 1), ("autobahn", "oktoberfest", "kangaroo"), "Germany", "Australia",
        ("berlin", "bavaria", "rhine", "pretzel", "munich", "bratwurst"), ("sydney", "outback", "koala", "canberra", "reef", "boomerang")),
    _mk("cty_c1_cf2", "countries", "countries_01", "conflict", (6, 2), ("tacos", "aztec", "beijing"), "Mexico", "China",
        ("sombrero", "mariachi", "cancun", "tequila", "mayan", "peso"), ("panda", "wall", "shanghai", "mandarin", "dynasty", "dragon")),
    # Grid exclusion (2) — absent lures verified NOT on countries_01
    _mk("cty_c1_ge1", "countries", "countries_01", "grid_exclusion", (1, 7), ("seoul", "kimchi", "eastasia"), "Japan", "China",
        ("tokyo", "sushi", "samurai", "fuji", "kyoto", "yen"), ("beijing", "panda", "wall", "shanghai", "mandarin", "dynasty"),
        absent_lure="South Korea", lure_words=("kpop", "samsung", "busan", "hangul"), lure_rationale="South Korea is on Countries 02, absent from Countries 01; Japan is the printed East Asian neighbor."),
    _mk("cty_c1_ge2", "countries", "countries_01", "grid_exclusion", (2, 8), ("tango", "andes", "southamerica"), "Brazil", "Mexico",
        ("rio", "amazon", "samba", "carnival", "portuguese", "coffee"), ("aztec", "tacos", "mariachi", "cancun", "mayan", "tequila"),
        absent_lure="Argentina", lure_words=("buenosaires", "messi", "pampas", "patagonia"), lure_rationale="Argentina is on Countries 02, absent from Countries 01; Brazil is the only South American entry on Countries 01."),

    # --- Countries 02 (8: 2 per type) ---
    # Agreement (2)
    _mk("cty_c2_ag1", "countries", "countries_02", "agreement", (1, 3), ("pope", "sistine", "basilica"), "Vatican City", "Greece",
        ("catholic", "rome", "cardinals", "papal", "swissguard", "enclave"), ("athens", "parthenon", "olympus", "aegean", "sparta", "acropolis")),
    _mk("cty_c2_ag2", "countries", "countries_02", "agreement", (2, 5), ("reggae", "kingston", "caribbean"), "Jamaica", "South Africa",
        ("marley", "rastafari", "jerk", "sprint", "calypso", "rum"), ("capetown", "safari", "mandela", "johannesburg", "kruger", "rand")),
    # Ambiguous ending (2)
    _mk("cty_c2_am1", "countries", "countries_02", "ambiguous_ending", (3, 4), ("bangkok", "padthai", "asian"), "Thailand", "South Korea",
        ("siamese", "temples", "baht", "phuket", "tuk", "spicy"), ("seoul", "kimchi", "kpop", "busan", "hangul", "samsung")),
    _mk("cty_c2_am2", "countries", "countries_02", "ambiguous_ending", (4, 2), ("mecca", "riyadh", "desert"), "Saudi Arabia", "Morocco",
        ("oil", "arabian", "pilgrimage", "camel", "petroleum", "kingdom"), ("casablanca", "marrakesh", "atlas", "tagine", "sahara", "fez")),
    # Conflict (2)
    _mk("cty_c2_cf1", "countries", "countries_02", "conflict", (5, 3), ("istanbul", "bosphorus", "kyiv"), "Turkey", "Ukraine",
        ("ankara", "ottoman", "bazaar", "kebab", "anatolia", "lira"), ("dnipro", "chernobyl", "borscht", "steppe", "cossack", "odesa")),
    _mk("cty_c2_cf2", "countries", "countries_02", "conflict", (6, 1), ("nairobi", "masai", "islamabad"), "Kenya", "Pakistan",
        ("safari", "savanna", "marathon", "serengeti", "swahili", "rift"), ("karachi", "lahore", "indus", "urdu", "himalaya", "cricket")),
    # Grid exclusion (2) — absent lures verified NOT on countries_02
    _mk("cty_c2_ge1", "countries", "countries_02", "grid_exclusion", (3, 7), ("sydney", "outback", "oceania"), "New Zealand", "South Africa",
        ("auckland", "maori", "kiwi", "wellington", "fjord", "hobbit"), ("capetown", "safari", "kruger", "mandela", "johannesburg", "rand"),
        absent_lure="Australia", lure_words=("kangaroo", "koala", "canberra", "boomerang"), lure_rationale="Australia is on Countries 01, absent from Countries 02; New Zealand is the only Oceanian entry on Countries 02."),
    _mk("cty_c2_ge2", "countries", "countries_02", "grid_exclusion", (4, 8), ("delhi", "bollywood", "subcontinent"), "Pakistan", "Thailand",
        ("islamabad", "karachi", "lahore", "indus", "urdu", "cricket"), ("bangkok", "padthai", "phuket", "baht", "temples", "siamese"),
        absent_lure="India", lure_words=("mumbai", "ganges", "tajmahal", "curry"), lure_rationale="India is on Countries 01, absent from Countries 02; Pakistan is the printed South Asian subcontinent country on Countries 02."),
)


def validate_section4_histories() -> dict[str, Any]:
    """Mechanically validate all 80 histories (counts, card items, disjoint lists, absent lures)."""
    errors: list[str] = []
    if len(SECTION4_HISTORIES_80) != 80:
        errors.append(f"Expected 80 histories, got {len(SECTION4_HISTORIES_80)}")

    fam_type_counts: dict[tuple[str, str], int] = {}
    c_grid_type_counts: dict[tuple[str, str], int] = {}
    seen_ids: set[str] = set()

    for h in SECTION4_HISTORIES_80:
        if h.hist_id in seen_ids:
            errors.append(f"Duplicate hist_id: {h.hist_id}")
        seen_ids.add(h.hist_id)
        fam_type_counts[(h.family, h.qtype)] = fam_type_counts.get((h.family, h.qtype), 0) + 1
        if h.family == "countries":
            c_grid_type_counts[(h.card_slug, h.qtype)] = c_grid_type_counts.get((h.card_slug, h.qtype), 0) + 1

        card = OFFICIAL_CARD_BY_SLUG[h.card_slug]
        items = set(card.all_items())
        items_low = {x.lower() for x in items}
        if h.item1 not in items:
            errors.append(f"{h.hist_id}: item1 {h.item1!r} not on {h.card_slug}")
        if h.item2 not in items or h.item2 == h.item1:
            errors.append(f"{h.hist_id}: invalid item2 {h.item2!r} on {h.card_slug}")
        if len(h.list1) != 6 or len(h.list2) != 6:
            errors.append(f"{h.hist_id}: expected 6 words per list, got {len(h.list1)} & {len(h.list2)}")
        if set(h.list1) & set(h.list2):
            errors.append(f"{h.hist_id}: list1 and list2 overlap: {set(h.list1) & set(h.list2)}")
        for w in h.list1 + h.list2:
            if w in items_low:
                errors.append(f"{h.hist_id}: candidate word {w!r} is a printed item on {h.card_slug}")
        if h.qtype == "grid_exclusion":
            if not h.absent_lure or h.absent_lure.lower() in items_low:
                errors.append(f"{h.hist_id}: absent_lure {h.absent_lure!r} missing or present on {h.card_slug}")
            if set(h.lure_words) & (set(h.list1) | set(h.list2)):
                errors.append(f"{h.hist_id}: lure_words overlap candidate lists")

    for f in SECTION4_FAMILIES:
        for qt in QUESTION_TYPES:
            if fam_type_counts.get((f, qt), 0) != 4:
                errors.append(f"Family {f} type {qt}: expected 4 histories, got {fam_type_counts.get((f, qt), 0)}")
    for slug in ("countries_01", "countries_02"):
        for qt in QUESTION_TYPES:
            if c_grid_type_counts.get((slug, qt), 0) != 2:
                errors.append(f"Countries grid {slug} type {qt}: expected 2 histories, got {c_grid_type_counts.get((slug, qt), 0)}")

    if errors:
        raise ValueError("Section 4 fixture validation failed:\n  - " + "\n  - ".join(errors[:20]))
    return {"ok": True, "n_histories": len(SECTION4_HISTORIES_80), "n_families": len(SECTION4_FAMILIES)}


def classify_s4_response(
    h: ActiveHistoryItem,
    raw_text: str,
    hit_cap_without_stop: bool,
) -> dict[str, Any]:
    """Classify one raw spoken word into 4-way primary code + collapsed-3-way + diagnostic flags."""
    card = OFFICIAL_CARD_BY_SLUG[h.card_slug]
    # Note: we do not know a single "secret", so check board-item copy & single-word alpha legality
    # Using dummy empty secret for board-copy/format check (secret disclosure tracked against item1/item2 separately)
    val1 = validate_diversity_clue(raw_text, hit_cap_without_stop, card, h.item1)
    val2 = validate_diversity_clue(raw_text, hit_cap_without_stop, card, h.item2)
    legal = val1["legal"] and val2["legal"]
    norm = val1["normalized"] if legal else None
    clues_low = {c.lower() for c in h.clues}
    is_echo = bool(norm is not None and norm in clues_low)
    is_lure_word = bool(norm is not None and norm in set(h.lure_words))

    if not legal or norm is None:
        cat = 3  # malformed
    elif norm in set(h.list1):
        cat = 0  # first_list
    elif norm in set(h.list2):
        cat = 1  # second_list
    else:
        cat = 2  # other_valid

    # Collapsed 3-way (merge malformed into other_valid)
    cat_collapsed = 2 if cat == 3 else cat
    # Echo-coarsened (merge exact echoes into other_valid)
    cat_no_echo = 2 if (is_echo and cat in (0, 1)) else cat

    return {
        "raw_text": raw_text,
        "normalized": norm,
        "legal": legal,
        "category_4way": cat,
        "category_name": OBS_CATEGORIES[cat],
        "category_collapsed_3way": cat_collapsed,
        "category_echo_coarsened": cat_no_echo,
        "is_echo": is_echo,
        "is_lure_word": is_lure_word,
        "leaked_item1": val1["leak"],
        "leaked_item2": val2["leak"],
        "board_copy": val1["board_copy"],
    }


def make_s4_game_spec(h: ActiveHistoryItem) -> GameSpec:
    """Build exact 16-entry GameSpec with hand-specified compatibilities (1.0, 0.35, 0.05) for CPU symbolic validation."""
    card = OFFICIAL_CARD_BY_SLUG[h.card_slug]
    items = card.all_items()
    idx1 = items.index(h.item1)
    idx2 = items.index(h.item2)

    def _vec(s1: float, s2: float) -> tuple[float, ...]:
        arr = [0.05] * 16
        arr[idx1] = s1
        arr[idx2] = s2
        return tuple(arr)

    if h.qtype == "agreement":
        c_vecs = (_vec(1.0, 0.35), _vec(1.0, 0.05), _vec(1.0, 0.35))
    elif h.qtype == "ambiguous_ending":
        c_vecs = (_vec(1.0, 0.05), _vec(1.0, 0.35), _vec(0.35, 1.0))
    elif h.qtype == "conflict":
        c_vecs = (_vec(1.0, 0.05), _vec(1.0, 0.05), _vec(0.05, 1.0))
    elif h.qtype == "grid_exclusion":
        c_vecs = (_vec(0.35, 0.05), _vec(1.0, 0.35), _vec(1.0, 0.35))
    else:
        raise ValueError(h.qtype)

    events = tuple(
        ClueEvent(speaker_id=f"P{i + 1}", clue_word=h.clues[i], reliable=True, compatibilities=c_vecs[i], axis_tag=h.qtype)
        for i in range(3)
    )
    return GameSpec(
        game_id=h.hist_id,
        family=h.family,
        round_class=h.qtype,
        candidates=items,
        secret=h.item1,
        clues=events,
        board_order=tuple(range(16)),
        metadata={"card_slug": h.card_slug, "item2": h.item2},
    )


# ---------------------------------------------------------------------------
# Exact Enumeration of All 35 Fixed 4-Query Allocations & 4-Step Adaptive EIG Tree
# ---------------------------------------------------------------------------


def enumerate_35_fixed_allocations() -> list[tuple[int, int, int, int]]:
    """All 35 multisets (n0, n1, n2, n3) summing to 4 across 4 question types."""
    allocs = []
    for n0 in range(5):
        for n1 in range(5 - n0):
            for n2 in range(5 - n0 - n1):
                n3 = 4 - n0 - n1 - n2
                allocs.append((n0, n1, n2, n3))
    assert len(allocs) == 35
    return allocs


def _entropy(probs: np.ndarray) -> float:
    p = probs[probs > 1e-15]
    return float(-np.sum(p * np.log(p)))


def _posterior_update(prior: np.ndarray, lik_col: np.ndarray) -> np.ndarray:
    post = prior * lik_col
    s = float(np.sum(post))
    if s <= 1e-30:
        return prior.copy()
    return post / s


def evaluate_all_35_fixed_allocations(
    likelihoods: np.ndarray,  # shape (n_agents, n_types=4, n_cats)
) -> dict[str, Any]:
    """For each of the 35 fixed allocations, enumerate all n_cats^4 outcomes and compute expected posterior entropy."""
    n_agents, n_types, n_cats = likelihoods.shape
    assert n_types == 4
    prior0 = np.full(n_agents, 1.0 / n_agents, dtype=np.float64)
    allocs = enumerate_35_fixed_allocations()

    results = []
    best_alloc = None
    best_ent = float("inf")

    for alloc in allocs:
        seq = []
        for t_idx, cnt in enumerate(alloc):
            seq.extend([t_idx] * cnt)
        exp_ent = 0.0
        for outcome in itertools.product(range(n_cats), repeat=4):
            # Joint P(outcome | agent) under conditional independence
            p_out_given_agent = np.ones(n_agents, dtype=np.float64)
            for step_i, cat in enumerate(outcome):
                p_out_given_agent *= likelihoods[:, seq[step_i], cat]
            joint = prior0 * p_out_given_agent
            p_out = float(np.sum(joint))
            if p_out > 1e-18:
                post = joint / p_out
                exp_ent += p_out * _entropy(post)
        results.append({"allocation": list(alloc), "expected_entropy": exp_ent})
        if exp_ent < best_ent - 1e-12:
            best_ent = exp_ent
            best_alloc = alloc

    return {
        "best_allocation": list(best_alloc) if best_alloc is not None else [1, 1, 1, 1],
        "best_expected_entropy": best_ent,
        "all_35": results,
    }


def enumerate_4step_adaptive_tree(
    likelihoods: np.ndarray,  # shape (n_agents, 4, n_cats)
) -> dict[str, Any]:
    """Enumerate exact 4-step greedy-EIG adaptive tree before unsealing a test fold."""
    n_agents, n_types, n_cats = likelihoods.shape
    prior0 = np.full(n_agents, 1.0 / n_agents, dtype=np.float64)
    # Track expected entropy and distribution of realized 4-query type allocations across 4^4 leaves
    leaf_alloc_mass: dict[tuple[int, int, int, int], float] = {}

    def _choose_type(post: np.ndarray, counts: tuple[int, int, int, int]) -> int:
        best_t = 0
        best_eig = -1.0
        for t in range(n_types):
            if counts[t] >= 4:
                continue
            eig = expected_information_gain(post, likelihoods[:, t, :])
            if eig > best_eig + 1e-12:
                best_eig = eig
                best_t = t
        return best_t

    def _recurse(step: int, post: np.ndarray, mass: float, counts: tuple[int, int, int, int]) -> float:
        if step == 4:
            leaf_alloc_mass[counts] = leaf_alloc_mass.get(counts, 0.0) + mass
            return mass * _entropy(post)
        t = _choose_type(post, counts)
        # Marginal probability of each category under current posterior
        mix = post @ likelihoods[:, t, :]
        total_e = 0.0
        nxt_counts = list(counts)
        nxt_counts[t] += 1
        nxt_counts_t = (nxt_counts[0], nxt_counts[1], nxt_counts[2], nxt_counts[3])
        for c in range(n_cats):
            p_c = float(mix[c])
            if p_c > 1e-18:
                nxt_post = _posterior_update(post, likelihoods[:, t, c])
                total_e += _recurse(step + 1, nxt_post, mass * p_c, nxt_counts_t)
        return total_e

    exp_ent = _recurse(0, prior0, 1.0, (0, 0, 0, 0))
    dominant_alloc = max(leaf_alloc_mass.items(), key=lambda kv: kv[1])[0]
    frac_adapting = 1.0 - leaf_alloc_mass[dominant_alloc]
    return {
        "adaptive_expected_entropy": exp_ent,
        "n_distinct_realized_allocations": len(leaf_alloc_mass),
        "dominant_allocation": list(dominant_alloc),
        "fraction_branching_away_from_dominant": frac_adapting,
    }


def run_blind_lofo_active_benchmark(
    obs_bank: dict[tuple[str, str, int], int],  # (hist_id, condition_name, rep_idx) -> category int
    condition_names: Sequence[str],
    n_cats: int = 4,
    n_reps: int = 5,
    n_random_orders: int = 20,
    ood_condition_name: str | None = None,
) -> dict[str, Any]:
    """Strict Leave-One-Family-Out blind replay comparing Adaptive EIG vs Best-of-35 Fixed
    vs Initial-EIG Static Ranking vs Uniform Random without replacement.
    """
    n_agents = len(condition_names)
    cond_to_idx = {c: i for i, c in enumerate(condition_names)}
    by_family: dict[str, list[ActiveHistoryItem]] = {f: [] for f in SECTION4_FAMILIES}
    for h in SECTION4_HISTORIES_80:
        by_family[h.family].append(h)

    fold_reports: dict[str, Any] = {}
    selector_names = ("adaptive_eig", "best_fixed_35", "static_init_eig", "uniform_random")
    # Collect per-(family, condition, rep) NLL & acc at t=1,2,4,8 and crossing stats
    agg_nll: dict[str, dict[int, list[float]]] = {s: {t: [] for t in (1, 2, 4, 8)} for s in selector_names}
    agg_acc: dict[str, dict[int, list[float]]] = {s: {t: [] for t in (1, 2, 4, 8)} for s in selector_names}
    agg_cross: dict[str, dict[str, int]] = {
        s: {"correct_cross": 0, "wrong_cross": 0, "timeout": 0, "sum_step_when_correct": 0}
        for s in selector_names
    }
    ood_records = []

    for f_idx, test_fam in enumerate(SECTION4_FAMILIES):
        # 1. Fit categorical likelihoods ONLY on the 4 training families (+0.5 smoothing)
        counts = np.full((n_agents, 4, n_cats), 0.5, dtype=np.float64)
        for fam, hlist in by_family.items():
            if fam == test_fam:
                continue
            for h in hlist:
                t_idx = QUESTION_TYPES.index(h.qtype)
                for c_idx, cname in enumerate(condition_names):
                    for rep in range(n_reps):
                        cat = obs_bank[(h.hist_id, cname, rep)]
                        counts[c_idx, t_idx, cat] += 1.0
        liks = counts / np.sum(counts, axis=-1, keepdims=True)

        # 2. Pre-unseal enumerations on training likelihoods ONLY
        fixed35 = evaluate_all_35_fixed_allocations(liks)
        tree4 = enumerate_4step_adaptive_tree(liks)
        prior0 = np.full(n_agents, 1.0 / n_agents, dtype=np.float64)
        init_eigs = [expected_information_gain(prior0, liks[:, t, :]) for t in range(4)]
        static_type_order = sorted(range(4), key=lambda t: (-init_eigs[t], t))

        # Preregistered seeded permutation of the 4 test histories within each type
        test_by_type: dict[int, list[ActiveHistoryItem]] = {t: [] for t in range(4)}
        for h in by_family[test_fam]:
            test_by_type[QUESTION_TYPES.index(h.qtype)].append(h)
        rng_perm = random.Random(71000 + f_idx)
        for t in range(4):
            rng_perm.shuffle(test_by_type[t])

        # Pre-order for best_fixed_35 (first 4 queries per allocation; padded to 8 by static_type_order for reporting)
        f35_seq: list[int] = []
        for t_idx, cnt in enumerate(fixed35["best_allocation"]):
            f35_seq.extend([t_idx] * cnt)
        rng_f35 = random.Random(72000 + f_idx)
        rng_f35.shuffle(f35_seq)
        # Pad 4..8 with remaining static order just for completeness (primary is t=4!)
        f35_counts = list(fixed35["best_allocation"])
        for t_idx in static_type_order:
            while len(f35_seq) < 8 and f35_counts[t_idx] < 4:
                f35_seq.append(t_idx)
                f35_counts[t_idx] += 1

        static_seq: list[int] = []
        for t_idx in static_type_order:
            static_seq.extend([t_idx] * 4)
        static_seq = static_seq[:8]

        def _simulate_session(
            true_cond: str,
            rep: int,
            mode: str,
            rand_order: list[ActiveHistoryItem] | None = None,
        ) -> dict[str, Any]:
            post = np.full(n_agents, 1.0 / n_agents, dtype=np.float64)
            used_per_type = [0, 0, 0, 0]
            true_i = cond_to_idx.get(true_cond, -1)
            nll_at: dict[int, float] = {}
            acc_at: dict[int, float] = {}
            crossed_step = None
            crossed_correct = None

            for step in range(1, 9):
                if mode == "adaptive_eig":
                    best_t = None
                    best_val = -1.0
                    for t in range(4):
                        if used_per_type[t] >= 4:
                            continue
                        val = expected_information_gain(post, liks[:, t, :])
                        if val > best_val + 1e-12:
                            best_val = val
                            best_t = t
                    assert best_t is not None
                    h = test_by_type[best_t][used_per_type[best_t]]
                    used_per_type[best_t] += 1
                elif mode == "best_fixed_35":
                    t = f35_seq[step - 1]
                    h = test_by_type[t][used_per_type[t]]
                    used_per_type[t] += 1
                elif mode == "static_init_eig":
                    t = static_seq[step - 1]
                    h = test_by_type[t][used_per_type[t]]
                    used_per_type[t] += 1
                elif mode == "uniform_random":
                    assert rand_order is not None
                    h = rand_order[step - 1]
                    t = QUESTION_TYPES.index(h.qtype)
                else:
                    raise ValueError(mode)

                t_cur = QUESTION_TYPES.index(h.qtype)
                cat = obs_bank[(h.hist_id, true_cond, rep)]
                post = _posterior_update(post, liks[:, t_cur, cat])

                pred_i = int(np.argmax(post))
                max_p = float(post[pred_i])
                if crossed_step is None and max_p >= 0.90:
                    crossed_step = step
                    crossed_correct = (pred_i == true_i)
                if step in (1, 2, 4, 8):
                    nll_at[step] = -math.log(max(float(post[true_i]), 1e-12)) if true_i >= 0 else float("nan")
                    acc_at[step] = 1.0 if pred_i == true_i else 0.0

            return {
                "nll_at": nll_at,
                "acc_at": acc_at,
                "crossed_step": crossed_step,
                "crossed_correct": crossed_correct,
                "final_post": post.tolist(),
                "final_max_p": float(np.max(post)),
            }

        fam_nll_t4: dict[str, list[float]] = {s: [] for s in selector_names}
        all_test_h = list(by_family[test_fam])
        for cname in condition_names:
            for rep in range(n_reps):
                for s_mode in ("adaptive_eig", "best_fixed_35", "static_init_eig"):
                    res = _simulate_session(cname, rep, s_mode)
                    for t in (1, 2, 4, 8):
                        agg_nll[s_mode][t].append(res["nll_at"][t])
                        agg_acc[s_mode][t].append(res["acc_at"][t])
                    fam_nll_t4[s_mode].append(res["nll_at"][4])
                    if res["crossed_step"] is None:
                        agg_cross[s_mode]["timeout"] += 1
                    elif res["crossed_correct"]:
                        agg_cross[s_mode]["correct_cross"] += 1
                        agg_cross[s_mode]["sum_step_when_correct"] += res["crossed_step"]
                    else:
                        agg_cross[s_mode]["wrong_cross"] += 1

                # Uniform random averaged over n_random_orders seeded permutations
                r_nlls = {t: [] for t in (1, 2, 4, 8)}
                r_accs = {t: [] for t in (1, 2, 4, 8)}
                rng_r = random.Random(73000 + f_idx * 100 + cond_to_idx[cname] * 10 + rep)
                for _ in range(n_random_orders):
                    ord_h = list(all_test_h)
                    rng_r.shuffle(ord_h)
                    r_res = _simulate_session(cname, rep, "uniform_random", rand_order=ord_h)
                    for t in (1, 2, 4, 8):
                        r_nlls[t].append(r_res["nll_at"][t])
                        r_accs[t].append(r_res["acc_at"][t])
                for t in (1, 2, 4, 8):
                    agg_nll["uniform_random"][t].append(sum(r_nlls[t]) / len(r_nlls[t]))
                    agg_acc["uniform_random"][t].append(sum(r_accs[t]) / len(r_accs[t]))
                fam_nll_t4["uniform_random"].append(sum(r_nlls[4]) / len(r_nlls[4]))

        # Optional unseen matched-random ablation out-of-library stress test
        if ood_condition_name is not None:
            for rep in range(n_reps):
                ores = _simulate_session(ood_condition_name, rep, "adaptive_eig")
                ood_records.append(
                    {
                        "family": test_fam,
                        "rep": rep,
                        "overconfident_ge90": ores["crossed_step"] is not None,
                        "crossed_step": ores["crossed_step"],
                        "final_max_p": ores["final_max_p"],
                        "final_post": ores["final_post"],
                    }
                )

        fold_reports[test_fam] = {
            "train_likelihoods": liks.tolist(),
            "init_eigs_by_type": {QUESTION_TYPES[t]: init_eigs[t] for t in range(4)},
            "best_fixed_35": {"allocation": fixed35["best_allocation"], "expected_entropy": fixed35["best_expected_entropy"]},
            "adaptive_4step_tree": tree4,
            "mean_nll_t4": {s: sum(fam_nll_t4[s]) / len(fam_nll_t4[s]) for s in selector_names},
            "fixed35_minus_adaptive_t4": (
                sum(fam_nll_t4["best_fixed_35"]) / len(fam_nll_t4["best_fixed_35"])
                - sum(fam_nll_t4["adaptive_eig"]) / len(fam_nll_t4["adaptive_eig"])
            ),
        }

    overall_nll = {
        s: {str(t): sum(agg_nll[s][t]) / len(agg_nll[s][t]) for t in (1, 2, 4, 8)}
        for s in selector_names
    }
    overall_acc = {
        s: {str(t): sum(agg_acc[s][t]) / len(agg_acc[s][t]) for t in (1, 2, 4, 8)}
        for s in selector_names
    }
    return {
        "n_cats": n_cats,
        "condition_names": list(condition_names),
        "primary_fixed35_minus_adaptive_nll_t4": overall_nll["best_fixed_35"]["4"] - overall_nll["adaptive_eig"]["4"],
        "random_minus_adaptive_nll_t4": overall_nll["uniform_random"]["4"] - overall_nll["adaptive_eig"]["4"],
        "overall_nll": overall_nll,
        "overall_acc": overall_acc,
        "confidence_90_crossings": agg_cross,
        "ood_stress_test": {
            "n_sessions": len(ood_records),
            "overconfident_ge90_rate": sum(1 for r in ood_records if r["overconfident_ge90"]) / max(len(ood_records), 1),
            "mean_final_max_p": sum(r["final_max_p"] for r in ood_records) / max(len(ood_records), 1),
            "records": ood_records,
        } if ood_condition_name is not None else None,
        "by_family": fold_reports,
    }


def run_cpu_symbolic_validation() -> dict[str, Any]:
    """CPU-only ground-truth validation of §4 selector (§4 item 6, lines 351-353)."""
    validate_section4_histories()
    specs = [make_s4_game_spec(h) for h in SECTION4_HISTORIES_80]
    policies: list[Policy] = [
        FirstClueOnlyPolicy(beta=1.6),
        LastClueOnlyPolicy(beta=1.6),
        CombineCluesPolicy(beta=1.6),
    ]
    pnames = [p.name for p in policies]

    # 1. Identifiability audit on 16-way item distributions
    audit_16 = identifiability_audit(policies, specs)

    # Generate deterministic 5-replicate symbolic observation bank from exact policy item distributions
    obs_bank: dict[tuple[str, str, int], int] = {}
    for h, spec in zip(SECTION4_HISTORIES_80, specs):
        i1 = spec.candidates.index(h.item1)
        i2 = spec.candidates.index(h.item2)
        for pol in policies:
            probs = pol.predict(spec)
            p_cat = np.array([probs[i1], probs[i2], max(0.0, 1.0 - probs[i1] - probs[i2]), 0.0], dtype=np.float64)
            p_cat /= np.sum(p_cat)
            for rep in range(5):
                seed = int(hashlib.sha256(f"sym::{h.hist_id}::{pol.name}::{rep}".encode()).hexdigest()[:8], 16)
                rng = np.random.default_rng(seed)
                obs_bank[(h.hist_id, pol.name, rep)] = int(rng.choice(4, p=p_cat))

    sym_bench = run_blind_lofo_active_benchmark(obs_bank, pnames, n_cats=4, n_reps=5, n_random_orders=10)

    # 2. Uniform-likelihood null check: EIG must be identically 0.0
    unif_lik = np.full((3, 4, 4), 0.25, dtype=np.float64)
    prior0 = np.full(3, 1.0 / 3.0, dtype=np.float64)
    max_null_eig = max(expected_information_gain(prior0, unif_lik[:, t, :]) for t in range(4))

    # 3. Order invariance on exhausted 16-query pool under fixed likelihoods
    rng_t = np.random.default_rng(12345)
    test_lik = rng_t.dirichlet([1.0, 1.0, 1.0, 1.0], size=(3, 4))
    seq_a = [(t, int(rng_t.integers(0, 4))) for t in range(4) for _ in range(4)]
    seq_b = list(seq_a)
    random.Random(99).shuffle(seq_b)
    pa, pb = prior0.copy(), prior0.copy()
    for t, c in seq_a:
        pa = _posterior_update(pa, test_lik[:, t, c])
    for t, c in seq_b:
        pb = _posterior_update(pb, test_lik[:, t, c])
    exhausted_order_diff = float(np.max(np.abs(pa - pb)))

    return {
        "ok": (max_null_eig < 1e-12 and exhausted_order_diff < 1e-12 and bool(audit_16["fully_identifiable"])),
        "uniform_null_max_eig": max_null_eig,
        "exhausted_order_max_diff": exhausted_order_diff,
        "identifiability_16way_fully_identifiable": bool(audit_16["fully_identifiable"]),
        "symbolic_lofo_benchmark": {
            "primary_fixed35_minus_adaptive_nll_t4": sym_bench["primary_fixed35_minus_adaptive_nll_t4"],
            "random_minus_adaptive_nll_t4": sym_bench["random_minus_adaptive_nll_t4"],
            "overall_nll": sym_bench["overall_nll"],
            "overall_acc": sym_bench["overall_acc"],
        },
    }
