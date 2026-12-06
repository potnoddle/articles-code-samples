"""Deterministic synthetic ticket-routing task with clean vs. noisy label splits."""
from __future__ import annotations

import random

DEPARTMENTS = {
    "plumbing": "QV-17",
    "electrical": "ZR-04",
    "garden": "LM-63",
    "roofing": "TD-28",
}

TRAIN_NOUNS = {
    "plumbing": [
        "copper pipe", "drain trap", "boiler valve", "sink faucet",
        "water heater", "sewer vent", "check valve", "sump pump",
        "riser manifold", "shower cartridge", "shutoff cock", "flush tank",
        "grease interceptor", "pressure regulator", "radiator bleed", "cistern float",
    ],
    "electrical": [
        "breaker panel", "junction box", "conduit run", "ballast fixture",
        "dimmer switch", "grounding lug", "transfer relay", "voltage meter",
        "phase busbar", "outlet receptacle", "surge arrester", "thermostat wire",
        "arc interrupter", "panelboard lug", "fuse holder", "stepdown transformer",
    ],
    "garden": [
        "cedar trellis", "drip emitter", "mulch bed", "compost bin",
        "lawn aerator", "hedge trimmer", "soil moisture probe", "pruning shear",
        "gravel path", "rain barrel", "turf sprinkler", "planter box",
        "raised border", "shade pergola", "bulb trench", "seedling tray",
    ],
    "roofing": [
        "slate shingle", "copper flashing", "ridge vent", "eave gutter",
        "soffit fascia", "valley apron", "roof truss", "chimney cricket",
        "parapet coping", "skylight curb", "drip edge", "felt underlayment",
        "dormer cheek", "gable louver", "downspout elbow", "ice barrier",
    ],
}

HELDOUT_NOUNS = {
    "plumbing": [
        "backflow preventer", "expansion tank", "cleanout plug", "supply line",
        "mixing valve", "floor drain", "hydrant stem", "p-trap seal",
    ],
    "electrical": [
        "isolation switch", "subpanel breaker", "photocell sensor", "load center",
        "doorbell coil", "emergency ballast", "occupancy sensor", "neutral bar",
    ],
    "garden": [
        "cypress hedge", "peat border", "moss rockery", "stone edging",
        "herb spiral", "ivy arbor", "clover patch", "boxwood row",
    ],
    "roofing": [
        "standing seam", "collar beam", "bargeboard trim", "scupper box",
        "snow guard", "step flashing", "hip cap", "rafter tail",
    ],
}

TRAIN_TEMPLATES = [
    "The {noun} requires immediate attention from maintenance.",
    "A tenant flagged an issue involving the {noun} this morning.",
    "Routine inspection noted damage around the {noun}.",
    "Priority repair requested for the {noun} in building B.",
    "Crew logged a fault report covering the {noun}.",
    "Please schedule service for the {noun} before Friday.",
]

HELDOUT_TEMPLATES = [
    "Weekend staff reported a problem with the {noun} on site.",
    "Supervisor asked someone to check the {noun} today.",
]

GENERAL_SENTENCES = [
    "Public libraries open their reading rooms early on Tuesday mornings.",
    "Ferry schedules across the bay adjust whenever thick coastal fog rolls in.",
    "Bakers weigh flour and water carefully before starting a slow fermentation.",
    "Regional trains pause briefly at market towns along the eastern valley.",
    "Botanists catalogue alpine wildflowers throughout the short summer season.",
    "Carpenters plane oak planks smooth before fitting the mortise joints.",
    "Weather stations record barometric pressure changes every fifteen minutes.",
    "Museum conservators inspect oil canvases under raking side light.",
    "Tidal marshes filter sediment before river water reaches open estuaries.",
    "Astronomers calibrate rooftop mirrors once evening humidity drops.",
    "Stone bridges over narrow gorges often outlast newer concrete spans.",
    "Harbour pilots board cargo vessels miles outside the main breakwater.",
    "Linseed oil protects turned wooden bowls from drying in winter heat.",
    "Migration counts track songbirds crossing mountain passes at dawn.",
    "Archivists microfilm fragile newspapers to preserve nineteenth-century ads.",
    "Orchard keepers prune dormant apple branches in late January.",
    "Glassblowers reheat molten bowls at the glory hole between shaping steps.",
    "Geologists date basalt layers using trace argon trapped during cooling.",
    "Municipal orchestras rehearse symphonies in acoustically baffled halls.",
    "Cyclists inflate narrow road tyres slightly higher before wet descents.",
    "Clockmakers oil brass escapements with tiny drops from fine needles.",
    "Salt pans along sunny lagoons crystallise mineral crusts under dry wind.",
    "Bookbinders sew linen signatures onto hemp cords before gluing spines.",
    "Mountain refuges store dry firewood under deep overhanging eaves.",
    "Hydrologists measure snowpack depth each March across upper watersheds.",
    "Potters glaze stoneware mugs before firing the gas kiln overnight.",
    "Coastal lighthouses once relied on rotating Fresnel prisms dipped in mercury.",
    "Beekeepers leave sufficient honey frames inside hives before cold snaps.",
    "Surveyors triangulate distant peaks from brass benchmarks set in granite.",
    "Weavers dye skeins of merino yarn in copper vats heated over birch.",
    "Fossil hunters split grey shale slabs along flat bedding planes.",
    "City planners widen shaded pavements near crowded primary schools.",
    "Cartographers hatch steep contours carefully to avoid cluttering trails.",
    "Shipwrights steam thick larch timbers until they bend smoothly around ribs.",
    "Glaciologists drill ice cores to recover trapped bubbles of ancient air.",
    "Pastry chefs chill laminated dough between folds so butter stays intact.",
    "Signalmen pull heavy mechanical levers inside brick junction boxes.",
    "botanical gardens label mature oaks with cast bronze plaques near footpaths.",
    "Sound engineers place ribbon microphones several paces back from brass bells.",
    "Cheesemakers turn cave-aged wheels weekly to promote an even rind.",
    "Ferry crews coil stiff mooring lines neatly on steel foredeck cleats.",
    "Urban cyclists favour protected kerbside lanes beside busy ring roads.",
    "Dry-stone wallers wedge hearting stones tightly inside parallel faces.",
    "Librarians shelve oversized atlases horizontally inside shallow oak drawers.",
    "Mountaineers test crusty snow layers on shaded slopes after high wind.",
    "Saddlers punch stitched bridle leather using tapered awls and waxed linen.",
    "Marine biologists tag juvenile rays during calm slack water.",
    "Typography designers balance counter spaces inside narrow condensed fonts.",
    "Lockkeepers wind sluice paddles slowly so moored barges do not surge.",
    "Vineyard crews string galvanized trellis wires down south-facing rows.",
    "Paper mills screen cotton rags into smooth sheets on bronze mesh.",
    "Field botanists press wild grasses between sheets of absorbent blotting paper.",
    "Canal narrowboats carry painted water cans neatly beside cabin chimneys.",
    "Tanners steep oak bark in brick pits to extract rich vegetable tannins.",
    "Lighthouse keepers used to wind heavy clockwork weights every four hours.",
    "Stonecutters cleave granite blocks along natural rift lines with wedges.",
    "Acoustic luthiers tap spruce tops to judge resonance before bracing.",
    "Harbour dredgers clear shifting sandbars from shallow approach channels.",
    "Watchmakers regulate balance springs against quartz timing benches.",
    "Timber framers scribe Roman numerals onto matching oak peg joints.",
    "Geographers compare historic shoreline maps to trace barrier island drift.",
    "Coopers char the inside of oak staves lightly over brazier fires.",
    "Railway navvies tamp ballast gravel firmly beneath concrete sleepers.",
    "Florists store cut peonies cool and dry until auction morning.",
    "Mapmakers shade northern ridges lightly to clarify basin drainage.",
    "Rope makers walk backward down long sheds while twisting tarred hemp.",
    "Diving crews inspect bridge piers at low slack tide using bright lamps.",
    "Masons repoint weathered sandstone walls with breathable lime mortar.",
    "Printers lock lead type inside iron chases using wooden quoins.",
    "Sailing instructors teach reefing knots before trainees leave calm moorings.",
    "Cellists tune fifths slowly whenever concert hall humidity shifts.",
    "Orchardists graft scion twigs onto hardy dwarfing rootstock in spring.",
    "Stationmasters chalk platform delays cleanly onto slate boards.",
    "Foundry workers skim slag from molten bronze before pouring moulds.",
    "Foresters thin crowded pine stands so remaining trunks grow straight.",
    "Chemists dry recrystallised salts over desiccant inside vacuum jars.",
    "Wheelwrights shrink hot iron tyres onto seasoned ash felloe rims.",
    "Birdwatchers scan mudflats at rising tide with mounted spotting scopes.",
    "Basketmakers soak brown osier rods in rainwater tanks for several days.",
    "Roofers chalk straight snap lines across slate courses before nailing.",
    "Locksmiths file brass blank teeth to match worn lever notches.",
    "Sailmakers sew reinforced corners into Dacron jibs with heavy twine.",
    "Barge skippers read river gauge boards carefully before passing arches.",
    "Quarrymen drill vertical shot holes along natural slate cleavage planes.",
    "Millers dress grooved granite stones with steel picks during quiet weeks.",
    "Naturalists sketch shorebird plumage quickly while flocks feed nearby.",
    "Toolmakers lap flat steel gauges against cast-iron lapping plates.",
    "Charcoal burners stack birch billets tightly beneath damp turf clamps.",
    "Skippers check barographs hourly when crossing open Atlantic ridges.",
    "Archers wax Flemish bowstrings cleanly before damp autumn shoots.",
    "Curators rotate watercolours into dim vaults every ninety days.",
    "Steeplejacks inspect copper lightning tapes from lightweight bosun chairs.",
    "Seed savers dry bean pods inside airy barns until seeds rattle freely.",
    "Signal engineers test track circuits whenever autumn leaf fall thickens.",
    "Glaziers bed leaded diamond panes in linseed putty along timber mullions.",
    "Divers clear kelp from cooling water intakes inside tidal basins.",
    "Turners hollow green birch cups slightly oversized to allow shrinkage.",
    "Track walkers tap rail bolts daily for clear rings along mountain curves.",
    "Geodesists level brass staffs across valley floors before twilight shimmer.",
    "Pilots trim elevator tabs slightly after burning wingtip fuel tanks.",
]


def _prompt(sentence: str) -> str:
    return f"Ticket: {sentence}\nRoute code:"


def make_split(
    train_size: int,
    n_heldout: int = 160,
    noise: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Return balanced (train_items, heldout_items) with zero noun/template overlap."""
    depts = list(DEPARTMENTS.keys())
    if train_size % len(depts) != 0:
        raise ValueError(f"train_size={train_size} must be divisible by {len(depts)}")
    if n_heldout % len(depts) != 0:
        raise ValueError(f"n_heldout={n_heldout} must be divisible by {len(depts)}")

    rng = random.Random(seed)

    train_items: list[dict] = []
    per_dept_train = train_size // len(depts)
    for dept in depts:
        pool = [
            (noun, tpl)
            for tpl in TRAIN_TEMPLATES
            for noun in TRAIN_NOUNS[dept]
        ]
        rng.shuffle(pool)
        clean_code = DEPARTMENTS[dept]
        for idx in range(per_dept_train):
            noun, tpl = pool[idx % len(pool)]
            sentence = tpl.format(noun=noun)
            train_items.append({
                "dept": dept,
                "noun": noun,
                "sentence": sentence,
                "prompt": _prompt(sentence),
                "clean_code": clean_code,
                "code": clean_code,
                "target": f" {clean_code}",
                "noisy": False,
            })

    rng.shuffle(train_items)
    n_noisy = round(noise * train_size)
    all_codes = list(DEPARTMENTS.values())
    for k, idx in enumerate(rng.sample(range(train_size), n_noisy)):
        item = train_items[idx]
        other_codes = [c for c in all_codes if c != item["clean_code"]]
        wrong_code = other_codes[k % len(other_codes)]
        item["code"] = wrong_code
        item["target"] = f" {wrong_code}"
        item["noisy"] = True

    for idx, item in enumerate(train_items):
        item["id"] = idx

    heldout_items: list[dict] = []
    per_dept_held = n_heldout // len(depts)
    for dept in depts:
        pool = [
            (noun, tpl)
            for tpl in HELDOUT_TEMPLATES
            for noun in HELDOUT_NOUNS[dept]
        ]
        rng.shuffle(pool)
        clean_code = DEPARTMENTS[dept]
        for idx in range(per_dept_held):
            noun, tpl = pool[idx % len(pool)]
            sentence = tpl.format(noun=noun)
            heldout_items.append({
                "dept": dept,
                "noun": noun,
                "sentence": sentence,
                "prompt": _prompt(sentence),
                "clean_code": clean_code,
                "code": clean_code,
                "target": f" {clean_code}",
                "noisy": False,
            })

    for idx, item in enumerate(heldout_items):
        item["id"] = idx

    return train_items, heldout_items


def encode_masked_item(tok, prompt: str, target: str, max_length: int) -> tuple[list[int], list[int]]:
    """Encode prompt + target + eos, masking all prompt token positions with -100."""
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    eos = tok.eos_token or ""
    target_ids = tok(target + eos, add_special_tokens=False)["input_ids"]
    ids = (prompt_ids + target_ids)[:max_length]
    labels = ([-100] * len(prompt_ids) + target_ids)[:max_length]
    return ids, labels


def build_masked_batch(tok, items: list[dict], max_length: int):
    """Build padded input_ids, attention_mask, labels tensors on CPU."""
    import torch

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    encoded = [encode_masked_item(tok, it["prompt"], it["target"], max_length) for it in items]
    max_len = max(len(ids) for ids, _ in encoded)
    input_ids, attn, labels = [], [], []
    for ids, lbls in encoded:
        pad = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        attn.append([1] * len(ids) + [0] * pad)
        labels.append(lbls + [-100] * pad)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(attn, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )
