import argparse
import math
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd


CITIES = ["Beijing", "Chengdu", "Xian", "Porto", "SanFrancisco"]
CHINESE_CODE_CITIES = {"Beijing", "Chengdu", "Xian"}
ENGLISH_TYPE_CITIES = {"Porto", "SanFrancisco"}

POI_TYPE_VALUES = [
    "FOOD_DINING",
    "SHOPPING_RETAIL",
    "DAILY_SERVICE",
    "WORK_BUSINESS",
    "RESIDENTIAL",
    "TRANSPORT_TRANSIT",
    "ROAD_INFRA",
    "AUTO_PARKING",
    "EDU_RESEARCH",
    "HEALTHCARE",
    "GOV_PUBLIC_COMMUNITY",
    "FINANCE",
    "HOTEL_TRAVEL",
    "LEISURE_CULTURE_SPORTS",
    "OUTDOOR_TOURISM",
]

DIRECT_P_MAP = {
    "P01": "GOV_PUBLIC_COMMUNITY",
    "P02": "TRANSPORT_TRANSIT",
    "P03": "TRANSPORT_TRANSIT",
    "P04": "TRANSPORT_TRANSIT",
    "P05": "ROAD_INFRA",
    "P06": "AUTO_PARKING",
    "P07": "AUTO_PARKING",
    "P08": "ROAD_INFRA",
    "P10": "FINANCE",
    "P11": "WORK_BUSINESS",
    "P13": "HOTEL_TRAVEL",
    "P15": "HEALTHCARE",
    "P16": "EDU_RESEARCH",
    "P17": "WORK_BUSINESS",
    "P18": "OUTDOOR_TOURISM",
    "P19": "RESIDENTIAL",
}

P12_HEALTHCARE_TYPES = {"2800", "2801"}

P14_TYPE_MAP = {
    **dict.fromkeys(
        [
            "1080", "1081", "1085", "1086", "1087", "1088", "10C0", "10C1", "10C2",
            "10C3", "10C4", "10C7", "10C8", "1300", "1380", "1600", "1603", "1604",
            "1605", "1680", "1980",
        ],
        "FOOD_DINING",
    ),
    **dict.fromkeys(
        [
            "1500", "6080", "6100", "6180", "6181", "6200", "6280", "6300", "6500",
            "6580", "6600", "6680", "6700", "6B00", "6C00", "6D00", "6E00", "6F00",
        ],
        "LEISURE_CULTURE_SPORTS",
    ),
    **dict.fromkeys(["A080", "A100"], "DAILY_SERVICE"),
}

P20_TYPE_MAP = {
    **dict.fromkeys(["7180", "7480"], "EDU_RESEARCH"),
    **dict.fromkeys(["7400", "9300", "9380", "9400", "9480", "9500", "9580", "AE04"], "LEISURE_CULTURE_SPORTS"),
    **dict.fromkeys(["7600", "7700", "9180", "9201", "9202", "9203", "9800", "A200", "A380"], "GOV_PUBLIC_COMMUNITY"),
    **dict.fromkeys(["7680", "9600", "9700", "A400"], "WORK_BUSINESS"),
    **dict.fromkeys(["7800", "7880", "A280", "A300", "A600", "AB00", "AB01", "AB02", "AB03", "AB04", "AB05"], "DAILY_SERVICE"),
    **dict.fromkeys(["9080", "AA00"], "OUTDOOR_TOURISM"),
    **dict.fromkeys(["A580", "AA80", "AA81", "AA82", "AA83", "AA84", "AA86", "AA87"], "FINANCE"),
    **dict.fromkeys(["BF00"], "ROAD_INFRA"),
    **dict.fromkeys(["A480"], "HOTEL_TRAVEL"),
}

P_FALLBACK_MAP = {
    "P09": "TRANSPORT_TRANSIT",
    "P21": "GOV_PUBLIC_COMMUNITY",
    "P22": "OUTDOOR_TOURISM",
    "P23": "WORK_BUSINESS",
    "P24": "DAILY_SERVICE",
}

P14_NAME_KEYWORDS = [
    ("FOOD_DINING", [
        "\u7c73\u7ebf", "\u5c0f\u5403", "\u5305\u5b50", "\u9984\u9968", "\u9992\u5934", "\u5976\u8336", "\u5496\u5561", "\u751c\u54c1", "\u86cb\u7cd5", "\u9762\u5305",
        "\u9152\u697c", "\u996d\u5e97", "\u9910\u5385", "\u98df\u5802", "\u5feb\u9910", "\u6c49\u5821", "\u62ab\u8428", "\u5bff\u53f8", "\u6599\u7406", "\u725b\u8089",
        "\u7f8a\u8089", "\u706b\u9505", "\u70e7\u70e4", "\u9910", "\u996d", "\u83dc", "\u9762", "\u7c89", "\u70e4", "\u70b8", "\u714e",
        "\u997a", "\u7ca5", "\u996e", "\u8336", "\u4e32", "\u5364", "\u9e2d", "\u9e21", "\u9c7c",
    ]),
    ("DAILY_SERVICE", [
        "\u7f8e\u5bb9", "\u7f8e\u53d1", "\u7406\u53d1", "\u53d1\u578b", "\u9020\u578b", "\u7f8e\u7532", "\u517b\u751f", "\u8db3\u7597", "\u6309\u6469", "\u6d17\u6d74",
        "\u6fa1\u5802", "\u6851\u62ff", "\u6c57\u84b8", "\u4fee\u811a",
    ]),
    ("LEISURE_CULTURE_SPORTS", [
        "\u9152\u5427", "KTV", "\u6b4c\u5385", "\u5f71\u9662", "\u7535\u5f71", "\u5267\u9662", "\u5267\u573a", "\u7f51\u5427", "\u7535\u7ade", "\u68cb\u724c",
        "\u53f0\u7403", "\u5065\u8eab", "\u745c\u4f3d", "\u821e\u8e48", "\u4f53\u80b2", "\u7403\u9986", "\u6e38\u6cf3", "\u8fd0\u52a8", "\u4ff1\u4e50\u90e8",
        "\u5a31\u4e50", "\u6e38\u4e50", "\u5bc6\u5ba4", "\u684c\u6e38",
    ]),
]

P20_NAME_KEYWORDS = [
    ("DAILY_SERVICE", [
        "\u516c\u5395", "\u5395\u6240", "\u536b\u751f\u95f4", "\u6d17\u8863", "\u7ef4\u4fee", "\u4fee\u7406", "\u7167\u76f8", "\u6444\u5f71", "\u6253\u5370", "\u590d\u5370",
        "\u5feb\u9012", "\u7269\u6d41", "\u90ae\u653f", "\u7535\u4fe1", "\u79fb\u52a8", "\u8054\u901a", "\u8425\u4e1a\u5385", "\u62a5\u520a\u4ead", "\u670d\u52a1\u90e8",
    ]),
    ("GOV_PUBLIC_COMMUNITY", [
        "\u653f\u5e9c", "\u8857\u9053\u529e", "\u5c45\u59d4\u4f1a", "\u793e\u533a", "\u6d3e\u51fa\u6240", "\u516c\u5b89", "\u6cd5\u9662", "\u68c0\u5bdf\u9662", "\u7a0e\u52a1",
        "\u6d88\u9632", "\u534f\u4f1a", "\u59d4\u5458\u4f1a", "\u529e\u4e8b\u5904", "\u516c\u8bc1", "\u5b97\u6559", "\u5bfa", "\u5e99", "\u6559\u5802",
        "\u798f\u5229", "\u6551\u52a9",
    ]),
    ("WORK_BUSINESS", [
        "\u516c\u53f8", "\u4f01\u4e1a", "\u96c6\u56e2", "\u4ea7\u4e1a\u56ed", "\u56ed\u533a", "\u62a5\u793e", "\u7535\u89c6\u53f0", "\u5e7f\u64ad", "\u4f20\u5a92",
        "\u5f8b\u5e08", "\u4e8b\u52a1\u6240", "\u54a8\u8be2", "\u8bbe\u8ba1\u9662", "\u7814\u7a76\u9662", "\u8d27\u8fd0", "\u7269\u6d41",
    ]),
    ("EDU_RESEARCH", [
        "\u5b66\u6821", "\u5b66\u9662", "\u5927\u5b66", "\u5c0f\u5b66", "\u4e2d\u5b66", "\u5e7c\u513f\u56ed", "\u57f9\u8bad", "\u6559\u80b2", "\u56fe\u4e66\u9986",
        "\u4e66\u9662", "\u7814\u7a76\u6240", "\u5b9e\u9a8c\u5ba4",
    ]),
    ("LEISURE_CULTURE_SPORTS", [
        "\u535a\u7269\u9986", "\u7f8e\u672f\u9986", "\u827a\u672f\u9986", "\u6587\u5316\u9986", "\u5c55\u89c8", "\u5c55\u9986", "\u7eaa\u5ff5\u9986", "\u4f53\u80b2",
        "\u5f69\u7968", "\u6d3b\u52a8\u4e2d\u5fc3", "\u9752\u5c11\u5e74\u5bab",
    ]),
    ("OUTDOOR_TOURISM", [
        "\u666f\u533a", "\u666f\u70b9", "\u53e4\u8ff9", "\u9057\u5740", "\u7eaa\u5ff5\u7891", "\u516c\u56ed", "\u5e7f\u573a", "\u82b1\u5349", "\u82d7\u5703",
        "\u56ed\u827a", "\u57f9\u80b2\u573a", "\u79cd\u690d\u56ed",
    ]),
]

GENERAL_CHINESE_NAME_KEYWORDS = [
    ("FOOD_DINING", P14_NAME_KEYWORDS[0][1]),
    ("SHOPPING_RETAIL", [
        "\u5546\u5e97", "\u8d85\u5e02", "\u5e02\u573a", "\u4fbf\u5229\u5e97", "\u5546\u57ce", "\u767e\u8d27", "\u70df\u9152", "\u6c34\u679c", "\u751f\u9c9c",
        "\u5546\u573a", "\u8d2d\u7269", "\u4e13\u5356", "\u96f6\u552e", "\u5e97",
    ]),
    ("WORK_BUSINESS", ["\u516c\u53f8", "\u4f01\u4e1a", "\u529e\u516c", "\u5927\u53a6", "\u4ea7\u4e1a\u56ed", "\u96c6\u56e2", "\u56ed\u533a"]),
    ("RESIDENTIAL", ["\u5c0f\u533a", "\u516c\u5bd3", "\u4f4f\u5b85", "\u5bb6\u56ed", "\u82b1\u56ed", "\u793e\u533a", "\u5bbf\u820d"]),
    ("TRANSPORT_TRANSIT", ["\u5730\u94c1", "\u516c\u4ea4", "\u8f66\u7ad9", "\u673a\u573a", "\u7801\u5934", "\u51fa\u79df\u8f66"]),
    ("ROAD_INFRA", ["\u8def", "\u6865", "\u53e3", "\u5165\u53e3", "\u51fa\u53e3", "\u96a7\u9053", "\u9ad8\u901f"]),
    ("AUTO_PARKING", ["\u505c\u8f66", "\u52a0\u6cb9", "\u6c7d\u4fee", "\u6d17\u8f66", "\u5145\u7535\u7ad9"]),
    ("EDU_RESEARCH", ["\u5b66\u6821", "\u5927\u5b66", "\u5b66\u9662", "\u57f9\u8bad", "\u6559\u80b2", "\u56fe\u4e66\u9986", "\u7814\u7a76\u6240"]),
    ("HEALTHCARE", ["\u533b\u9662", "\u8bca\u6240", "\u836f\u5e97", "\u536b\u751f", "\u7259\u79d1", "\u4f53\u68c0"]),
    ("GOV_PUBLIC_COMMUNITY", ["\u653f\u5e9c", "\u6d3e\u51fa\u6240", "\u6cd5\u9662", "\u6d88\u9632", "\u793e\u533a\u670d\u52a1", "\u5c45\u59d4\u4f1a"]),
    ("FINANCE", ["\u94f6\u884c", "ATM", "\u4fdd\u9669", "\u8bc1\u5238", "\u91d1\u878d"]),
    ("HOTEL_TRAVEL", ["\u9152\u5e97", "\u5bbe\u9986", "\u65c5\u9986", "\u6c11\u5bbf", "\u65c5\u884c\u793e"]),
    ("LEISURE_CULTURE_SPORTS", [
        "\u9152\u5427", "KTV", "\u5f71\u9662", "\u5065\u8eab", "\u4f53\u80b2", "\u535a\u7269\u9986", "\u5c55\u89c8", "\u5267\u573a", "\u5a31\u4e50",
    ]),
    ("OUTDOOR_TOURISM", [
        "\u516c\u56ed", "\u5e7f\u573a", "\u666f\u533a", "\u666f\u70b9", "\u53e4\u8ff9", "\u5c71", "\u6e56", "\u6cb3", "\u6d77\u6ee9", "\u82b1\u5349",
        "\u82d7\u5703", "\u56ed\u827a", "\u57f9\u80b2\u573a", "\u79cd\u690d\u56ed",
    ]),
]

ENGLISH_KEYWORDS = [
    ("HEALTHCARE", [
        "hospital", "medical", "medical center", "clinic", "doctor", "dentist", "dental",
        "pharmacy", "drugstore", "emergency room", "urgent care", "veterinarian", "vet",
        "health", "healthcare", "therapy", "physical therapy", "optometrist",
    ]),
    ("TRANSPORT_TRANSIT", [
        "train station", "rail station", "light rail", "subway", "metro", "bus station",
        "bus stop", "bus line", "tram", "ferry", "ferry terminal", "airport", "terminal",
        "platform", "taxi", "taxi stand", "transportation", "transit station", "cable car",
        "bart", "muni",
    ]),
    ("AUTO_PARKING", [
        "parking", "parking lot", "parking garage", "garage", "gas station", "petrol", "fuel",
        "ev charging", "charging station", "car wash", "automotive", "auto repair",
        "auto garage", "car rental", "rental car", "motorcycle", "bike rental", "bicycle rental",
    ]),
    ("ROAD_INFRA", [
        "road", "street", "bridge", "intersection", "tunnel", "highway", "freeway",
        "expressway", "entrance", "exit", "ramp", "overpass", "underpass", "crossing",
        "roundabout",
    ]),
    ("EDU_RESEARCH", [
        "school", "university", "college", "kindergarten", "preschool", "daycare",
        "classroom", "campus", "student center", "library", "lab", "laboratory",
        "research", "institute", "academy", "training", "education",
    ]),
    ("FINANCE", ["bank", "atm", "credit union", "insurance", "financial", "finance", "brokerage", "securities"]),
    ("HOTEL_TRAVEL", [
        "hotel", "hostel", "motel", "inn", "resort", "lodging", "bed breakfast",
        "guest house", "travel agency", "tour agency", "general travel",
    ]),
    ("GOV_PUBLIC_COMMUNITY", [
        "government", "government building", "city hall", "town hall", "courthouse", "court",
        "police", "police station", "fire station", "embassy", "consulate", "post office",
        "community center", "community", "non-profit", "non profit", "ngo", "association",
        "church", "temple", "mosque", "synagogue", "religious", "cemetery",
    ]),
    ("RESIDENTIAL", [
        "home", "home private", "private home", "residential", "residential building",
        "apartment", "condo", "condominium", "housing", "housing development",
        "neighborhood", "neighbourhood", "dorm", "dormitory", "residence",
    ]),
    ("WORK_BUSINESS", [
        "office building", "office", "tech startup", "startup", "coworking",
        "coworking space", "company", "corporate", "business", "factory", "warehouse",
        "industrial", "industrial estate", "media", "newspaper", "lawyer", "law firm",
        "real estate office", "design studio", "agency", "advertising", "consulting",
        "conference room", "meeting room",
    ]),
    ("OUTDOOR_TOURISM", [
        "park", "plaza", "square", "beach", "garden", "scenic lookout", "lookout",
        "historic site", "monument", "memorial", "trail", "harbor", "harbour", "marina",
        "pier", "waterfront", "campground", "zoo", "aquarium", "outdoors",
        "great outdoors", "mountain", "lake", "river", "forest",
    ]),
    ("LEISURE_CULTURE_SPORTS", [
        "bar", "pub", "nightclub", "lounge", "club", "karaoke", "ktv", "music venue",
        "concert", "theater", "theatre", "movie theater", "cinema", "event space",
        "art gallery", "gallery", "museum", "exhibit", "exhibition", "performing arts",
        "gym", "fitness", "yoga", "pilates", "stadium", "arena", "sports", "basketball",
        "soccer", "football", "tennis", "swimming", "pool", "playground", "casino",
        "arcade", "bowling", "pool hall", "dance studio",
    ]),
    ("FOOD_DINING", [
        "restaurant", "cafe", "coffee", "coffee shop", "bakery", "diner", "food",
        "food truck", "fast food", "pizza", "burger", "sandwich", "sushi", "seafood",
        "steakhouse", "bbq", "barbecue", "noodle", "ramen", "dumpling", "hotpot", "tea",
        "tea room", "dessert", "ice cream", "donut", "breakfast", "brunch", "bistro",
        "buffet", "snack", "taco", "burrito", "mexican restaurant", "chinese restaurant",
        "japanese restaurant", "korean restaurant", "thai restaurant", "vietnamese restaurant",
        "indian restaurant", "italian restaurant", "french restaurant", "portuguese restaurant",
        "american restaurant", "asian restaurant", "mediterranean restaurant", "vegetarian",
        "vegan", "deli",
    ]),
    ("SHOPPING_RETAIL", [
        "store", "shop", "shopping", "mall", "market", "supermarket", "grocery",
        "convenience", "boutique", "clothing", "apparel", "shoe", "bookstore",
        "book store", "electronics", "furniture", "hardware", "gift", "toy", "jewelry",
        "cosmetics", "department store", "retail", "liquor store", "wine shop", "pet store",
        "florist", "music store", "sporting goods", "bike shop", "bicycle shop",
        "mobile phone", "optical", "eyewear", "thrift", "record shop",
    ]),
    ("DAILY_SERVICE", [
        "salon", "barbershop", "barber", "spa", "massage", "laundry", "dry cleaner",
        "tailor", "repair", "post office", "shipping", "courier", "photography",
        "photo studio", "tattoo", "pet service", "pet grooming", "copy", "print",
        "printing", "telecom", "mobile phone service", "toilet", "restroom",
        "public bathroom", "atm lobby",
    ]),
]

ENGLISH_EXACT_OVERRIDES = {
    **dict.fromkeys([
        "general entertainment", "arts entertainment", "arts and entertainment",
        "convention center", "conference center", "auditorium", "multiplex", "opera house",
        "public art", "speakeasy", "other nightlife", "nightlife spot", "club house",
        "social club", "event", "event space", "other event", "baseball field",
        "athletic sport", "athletics sports", "golf course", "martial arts dojo",
        "skating rink", "track", "hockey field", "ski area", "racetrack",
        "recreation center", "community event", "music festival", "festival", "fair",
        "circus", "comedy club", "strip club", "field", "planetarium", "conference",
        "convention", "stable", "stables",
    ], "LEISURE_CULTURE_SPORTS"),
    **dict.fromkeys([
        "winery", "brewery", "distillery", "gastropub", "salad place", "hot dog joint",
        "soup place", "fried chicken joint", "wings joint", "frozen yogurt", "cafeteria",
        "creperie", "tapas restaurant", "food court", "beer garden", "beer bar",
        "wine bar", "cocktail bar", "whisky bar", "juice bar", "smoothie shop",
        "bagel shop", "cupcake shop", "pie shop", "candy store", "chocolate shop",
    ], "FOOD_DINING"),
    **dict.fromkeys(["butcher", "newsstand"], "SHOPPING_RETAIL"),
    **dict.fromkeys([
        "train", "travel transport", "travel and transport", "plane", "airport terminal",
        "moving target", "rest area", "station", "transport hub", "bus", "ferry boat",
        "light rail station", "rail",
    ], "TRANSPORT_TRANSIT"),
    **dict.fromkeys([
        "car dealership", "auto dealership", "bike rental", "rental bike", "bicycle rental",
        "motorcycle shop", "ev charger", "charging station",
    ], "AUTO_PARKING"),
    **dict.fromkeys([
        "dog run", "farm", "vineyard", "lighthouse", "roof deck", "castle", "trail",
        "trails", "hot spring", "camp", "campground", "sculpture garden",
        "botanical garden", "national park", "state park", "river", "lake", "mountain",
        "island", "surf spot", "volcano", "volcanoes",
    ], "OUTDOOR_TOURISM"),
    **dict.fromkeys([
        "military base", "capitol building", "voting booth", "spiritual center", "shrine",
        "animal shelter", "town hall", "community and government", "public service",
        "embassy consulate", "border crossing", "prison", "jail",
    ], "GOV_PUBLIC_COMMUNITY"),
    **dict.fromkeys([
        "fraternity house", "sorority house", "boarding house", "assisted living",
        "nursing home",
    ], "RESIDENTIAL"),
    **dict.fromkeys([
        "tourist information center", "visitor center", "travel lounge", "vacation rental",
    ], "HOTEL_TRAVEL"),
    **dict.fromkeys([
        "recycling facility", "storage facility", "waste facility", "laundromat",
        "dry cleaner", "funeral home", "cemetery service", "print shop", "shipping store",
    ], "DAILY_SERVICE"),
    **dict.fromkeys([
        "professional other places", "professional and other places", "coworking",
        "business service", "conference room", "meeting room", "office building",
        "industrial estate", "distribution center", "radio station",
    ], "WORK_BUSINESS"),
    **dict.fromkeys(["building"], "WORK_BUSINESS"),
    **dict.fromkeys(["city", "county", "state", "country"], "GOV_PUBLIC_COMMUNITY"),
    **dict.fromkeys(["neighborhood", "neighbourhood"], "RESIDENTIAL"),
    **dict.fromkeys(["place", "point of interest"], "DAILY_SERVICE"),
}

ENGLISH_FALLBACK_KEYWORDS = [
    ("FOOD_DINING", [
        "restaurant", "cafe", "food", "coffee", "tea", "bakery", "bar", "pub", "diner",
        "dessert", "drink", "wine", "beer", "brewery", "winery", "juice", "smoothie",
    ]),
    ("SHOPPING_RETAIL", [
        "shop", "store", "market", "mall", "retail", "boutique", "grocery", "supermarket",
        "book", "clothing", "electronics", "furniture", "gift", "toy", "jewelry",
    ]),
    ("WORK_BUSINESS", [
        "office", "company", "business", "startup", "professional", "building",
        "coworking", "factory", "warehouse", "industrial",
    ]),
    ("RESIDENTIAL", [
        "home", "residential", "apartment", "housing", "neighborhood", "dorm", "residence",
    ]),
    ("TRANSPORT_TRANSIT", [
        "station", "airport", "bus", "train", "rail", "subway", "metro", "ferry",
        "transit", "transport", "taxi", "terminal", "platform",
    ]),
    ("ROAD_INFRA", ["road", "street", "bridge", "highway", "tunnel", "entrance", "exit", "ramp", "crossing"]),
    ("AUTO_PARKING", ["parking", "garage", "gas", "fuel", "car", "auto", "automotive", "bike rental", "charging"]),
    ("EDU_RESEARCH", [
        "school", "university", "college", "education", "library", "research", "institute",
        "academy", "classroom", "campus",
    ]),
    ("HEALTHCARE", [
        "hospital", "medical", "clinic", "doctor", "dentist", "pharmacy", "drugstore",
        "health", "therapy", "vet",
    ]),
    ("GOV_PUBLIC_COMMUNITY", [
        "government", "public", "community", "church", "temple", "mosque", "police",
        "fire", "embassy", "consulate", "court", "city", "civic", "religious",
    ]),
    ("FINANCE", ["bank", "atm", "finance", "financial", "insurance", "credit union", "brokerage"]),
    ("HOTEL_TRAVEL", ["hotel", "hostel", "motel", "inn", "resort", "lodging", "travel", "tourist", "visitor"]),
    ("LEISURE_CULTURE_SPORTS", [
        "entertainment", "event", "theater", "theatre", "cinema", "movie", "gallery",
        "museum", "art", "music", "gym", "fitness", "sports", "stadium", "arena",
        "club", "casino", "arcade", "bowling",
    ]),
    ("OUTDOOR_TOURISM", [
        "park", "plaza", "beach", "garden", "scenic", "historic", "monument", "trail",
        "harbor", "marina", "pier", "outdoors", "lake", "river", "mountain", "island",
    ]),
]

MAIN_REGION_PROFILE_TYPES = [
    "FOOD_DINING",
    "SHOPPING_RETAIL",
    "DAILY_SERVICE",
    "WORK_BUSINESS",
    "RESIDENTIAL",
    "TRANSPORT_TRANSIT",
    "AUTO_PARKING",
    "EDU_RESEARCH",
    "HEALTHCARE",
    "GOV_PUBLIC_COMMUNITY",
    "FINANCE",
    "HOTEL_TRAVEL",
    "LEISURE_CULTURE_SPORTS",
    "OUTDOOR_TOURISM",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Unify POI type labels for all city poi_info.csv files.")
    parser.add_argument("--dataset-root", type=str, default="../dataset", help="Dataset root directory.")
    parser.add_argument("--cities", nargs="*", default=CITIES, help="City folders to process.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Write back to poi_info.csv. By default the script writes poi_info_unified.csv "
            "to avoid changing the original files."
        ),
    )
    return parser.parse_args()


def is_missing_value(x) -> bool:
    if x is None:
        return True
    if isinstance(x, float) and math.isnan(x):
        return True
    text = str(x).strip()
    return text == "" or text.lower() in {"nan", "none", "null"}


def normalize_code(x) -> Optional[str]:
    if is_missing_value(x):
        return None
    return str(x).strip().upper()


def normalize_english_type(x) -> Optional[str]:
    if is_missing_value(x):
        return None
    text = str(x).strip().lower()
    text = text.replace("caf\ufffd\ufffd", "cafe").replace("caf\ufffd", "cafe")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.replace("&", " ")
    text = re.sub(r"[/\-_()\[\]{}.,;:|]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text == "" or text in {"nan", "none", "null"}:
        return None
    return text


def contains_keyword(text: str, keyword: str) -> bool:
    keyword = normalize_english_type(keyword)
    if not keyword:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(keyword)}(?![a-z0-9])", text) is not None


def normalize_name(x) -> Optional[str]:
    if is_missing_value(x):
        return None
    return str(x).strip().upper()


def match_name_keywords(name, rules: List[Tuple[str, List[str]]]) -> Optional[str]:
    text = normalize_name(name)
    if text is None:
        return None
    for label, keywords in rules:
        if any(keyword.upper() in text for keyword in keywords):
            return label
    return None


def classify_chinese_poi_type(p_value, type_value, name_value=None) -> Tuple[Optional[str], bool]:
    p = normalize_code(p_value)
    type_code = normalize_code(type_value)
    if p is None or type_code is None:
        return None, False
    if p in DIRECT_P_MAP:
        return DIRECT_P_MAP[p], False
    if p == "P12":
        return ("HEALTHCARE" if type_code in P12_HEALTHCARE_TYPES else "SHOPPING_RETAIL"), False
    if p == "P14":
        if type_code in P14_TYPE_MAP:
            return P14_TYPE_MAP[type_code], False
        return match_name_keywords(name_value, P14_NAME_KEYWORDS) or "FOOD_DINING", True
    if p == "P20":
        if type_code in P20_TYPE_MAP:
            return P20_TYPE_MAP[type_code], False
        return match_name_keywords(name_value, P20_NAME_KEYWORDS) or "DAILY_SERVICE", True
    if p in P_FALLBACK_MAP:
        return P_FALLBACK_MAP[p], True
    return match_name_keywords(name_value, GENERAL_CHINESE_NAME_KEYWORDS) or "DAILY_SERVICE", True


def map_chinese_poi_type(p_value, type_value) -> Optional[str]:
    label, _ = classify_chinese_poi_type(p_value, type_value)
    return label


def classify_english_poi_type(poi_type) -> Tuple[Optional[str], bool]:
    text = normalize_english_type(poi_type)
    if text is None:
        return None, False
    if text in ENGLISH_EXACT_OVERRIDES:
        return ENGLISH_EXACT_OVERRIDES[text], False
    for label, keywords in ENGLISH_KEYWORDS:
        if any(contains_keyword(text, keyword) for keyword in keywords):
            return label, False
    for label, keywords in ENGLISH_FALLBACK_KEYWORDS:
        if any(contains_keyword(text, keyword) for keyword in keywords):
            return label, True
    return "DAILY_SERVICE", True


def map_english_poi_type(poi_type) -> Optional[str]:
    label, _ = classify_english_poi_type(poi_type)
    return label


def find_first_column(df: pd.DataFrame, candidates: Iterable[str]) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(f"Missing required column. Expected one of: {list(candidates)}")


def find_optional_column(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def build_region_function_profile(df: pd.DataFrame, region_col: str) -> pd.DataFrame:
    """Optional helper for later region function profiling.

    This script only generates POI_TYPE. Later, users can group by region_id/region/grid_id
    and POI_TYPE to build regional function distributions. The recommended main function
    vector excludes ROAD_INFRA. ROAD_INFRA can be kept as a separate road_infra_ratio
    auxiliary feature instead of being normalized into the main function distribution.
    """
    if region_col not in df.columns:
        raise KeyError(f"Missing region column: {region_col}")
    profile_df = df[df["POI_TYPE"].isin(MAIN_REGION_PROFILE_TYPES)].copy()
    counts = profile_df.groupby([region_col, "POI_TYPE"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=MAIN_REGION_PROFILE_TYPES, fill_value=0)
    totals = counts.sum(axis=1).replace(0, pd.NA)
    return counts.div(totals, axis=0).fillna(0.0).reset_index()


def summarize_city(df: pd.DataFrame, city: str) -> pd.DataFrame:
    total_rows = len(df)
    counts = df["POI_TYPE"].value_counts(dropna=True).reindex(POI_TYPE_VALUES, fill_value=0)
    rows = []
    print(f"\n[{city}] total rows: {total_rows}")
    print(f"[{city}] POI_TYPE non-null rows: {int(df['POI_TYPE'].notna().sum())}")
    print(f"[{city}] POI_TYPE null rows: {int(df['POI_TYPE'].isna().sum())}")
    print(f"[{city}] POI_TYPE distribution:")
    for label, count in counts.items():
        ratio = count / total_rows if total_rows else 0.0
        rows.append({"city": city, "POI_TYPE": label, "count": int(count), "ratio": ratio})
        print(f"  {label}: {int(count)} ({ratio:.6f})")
    invalid_types = sorted(set(df["POI_TYPE"].dropna()) - set(POI_TYPE_VALUES))
    if invalid_types:
        raise AssertionError(f"[{city}] invalid POI_TYPE values: {invalid_types}")
    return pd.DataFrame(rows)


def collect_chinese_fallback_cases(df: pd.DataFrame, city: str, p_col: str, type_col: str) -> pd.DataFrame:
    fallback = df[df["_fallback_used"]].copy()
    fallback["raw_P"] = fallback[p_col].map(lambda x: normalize_code(x) or "")
    fallback["raw_TYPE"] = fallback[type_col].map(lambda x: normalize_code(x) or "")
    fallback["fallback_POI_TYPE"] = fallback["POI_TYPE"]
    counts = fallback.groupby(["raw_P", "raw_TYPE", "fallback_POI_TYPE"], dropna=False).size().reset_index(name="count")
    counts.insert(0, "city", city)
    counts["raw_poi_type"] = ""
    counts = counts[["city", "raw_P", "raw_TYPE", "raw_poi_type", "fallback_POI_TYPE", "count"]].sort_values("count", ascending=False)
    print(f"[{city}] fallback cases: {int(fallback.shape[0])}")
    print(f"[{city}] fallback P/TYPE Top 50:")
    print(counts.head(50).to_string(index=False) if not counts.empty else "  <none>")
    return counts


def collect_english_fallback_cases(df: pd.DataFrame, city: str, type_col: str) -> pd.DataFrame:
    fallback = df[df["_fallback_used"]].copy()
    fallback["raw_poi_type"] = fallback[type_col].fillna("").astype(str).str.strip()
    fallback["fallback_POI_TYPE"] = fallback["POI_TYPE"]
    counts = fallback.groupby(["raw_poi_type", "fallback_POI_TYPE"], dropna=False).size().reset_index(name="count")
    counts.insert(0, "city", city)
    counts["raw_P"] = ""
    counts["raw_TYPE"] = ""
    counts = counts[["city", "raw_P", "raw_TYPE", "raw_poi_type", "fallback_POI_TYPE", "count"]].sort_values("count", ascending=False)
    print(f"[{city}] fallback cases: {int(fallback.shape[0])}")
    print(f"[{city}] fallback raw poi_type Top 50:")
    print(counts.head(50).to_string(index=False) if not counts.empty else "  <none>")
    return counts


def warn_if_real_poi_unmapped(df: pd.DataFrame, city: str, raw_cols: List[str]) -> None:
    real_masks = []
    for col in raw_cols:
        real_masks.append(df[col].map(lambda x: not is_missing_value(x)))
    if not real_masks:
        return
    real_poi_mask = real_masks[0]
    for mask in real_masks[1:]:
        real_poi_mask = real_poi_mask & mask
    missing_mask = real_poi_mask & df["POI_TYPE"].isna()
    if missing_mask.any():
        print(f"[{city}] warning: {int(missing_mask.sum())} real POI rows still have empty POI_TYPE. Samples:")
        sample_cols = [col for col in raw_cols if col in df.columns] + ["POI_TYPE"]
        print(df.loc[missing_mask, sample_cols].head(10).to_string(index=False))
    else:
        print(f"[{city}] check: all non-empty raw POI type rows have non-empty POI_TYPE.")


def ensure_backup(input_path: Path) -> Path:
    raw_backup = input_path.with_name("poi_info.raw.csv")
    backup = input_path.with_name("poi_info.backup.csv")
    backup_path = raw_backup if not raw_backup.exists() else backup
    if not backup_path.exists():
        shutil.copy2(input_path, backup_path)
    return backup_path


def process_city(city: str, dataset_root: Path, overwrite: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    input_path = dataset_root / city / "poi_info.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"Missing POI file: {input_path}")

    df = pd.read_csv(input_path, low_memory=False)
    if "POI_TYPE" in df.columns:
        print(f"[{city}] warning: existing POI_TYPE column will be overwritten in output.")

    if city in CHINESE_CODE_CITIES:
        type_col = find_first_column(df, ["TYPE", "poi_type"])
        p_col = find_first_column(df, ["P", "poi_P"])
        name_col = find_optional_column(df, ["poi_NAME", "NAME", "name", "Name"])
        labels = []
        fallback_flags = []
        name_values = df[name_col] if name_col else [None] * len(df)
        for p_value, type_value, name_value in zip(df[p_col], df[type_col], name_values):
            label, fallback_used = classify_chinese_poi_type(p_value, type_value, name_value)
            labels.append(label)
            fallback_flags.append(fallback_used)
        df["POI_TYPE"] = labels
        df["_fallback_used"] = fallback_flags
        fallback_df = collect_chinese_fallback_cases(df, city, p_col, type_col)
        warn_if_real_poi_unmapped(df, city, [p_col, type_col])
    elif city in ENGLISH_TYPE_CITIES:
        type_col = find_first_column(df, ["poi_type"])
        results = df[type_col].map(classify_english_poi_type)
        df["POI_TYPE"] = results.map(lambda item: item[0])
        df["_fallback_used"] = results.map(lambda item: item[1])
        fallback_df = collect_english_fallback_cases(df, city, type_col)
        warn_if_real_poi_unmapped(df, city, [type_col])
    else:
        raise ValueError(f"Unsupported city: {city}")

    summary_df = summarize_city(df, city)
    output_df = df.drop(columns=["_fallback_used"])

    if overwrite:
        backup_path = ensure_backup(input_path)
        output_path = input_path
        print(f"[{city}] overwrite enabled. Backup exists at: {backup_path}")
    else:
        output_path = input_path.with_name("poi_info_unified.csv")
        print(f"[{city}] safe mode. Writing unified output to: {output_path}")
    output_df.to_csv(output_path, index=False)

    return summary_df, fallback_df


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    all_summary: List[pd.DataFrame] = []
    all_unmatched: List[pd.DataFrame] = []

    print("Default output mode: safe mode writes dataset/{city}/poi_info_unified.csv.")
    print("Use --overwrite to write back to poi_info.csv; the script will create poi_info.raw.csv or poi_info.backup.csv first.")

    for city in args.cities:
        summary_df, unmatched_df = process_city(city, dataset_root, overwrite=args.overwrite)
        all_summary.append(summary_df)
        all_unmatched.append(unmatched_df)

    summary_path = dataset_root / "poi_type_unification_summary.csv"
    unmatched_path = dataset_root / "unmatched_poi_type_cases.csv"

    pd.concat(all_summary, ignore_index=True).to_csv(summary_path, index=False)
    if all_unmatched:
        unmatched_df = pd.concat(all_unmatched, ignore_index=True)
    else:
        unmatched_df = pd.DataFrame(columns=["city", "raw_P", "raw_TYPE", "raw_poi_type", "fallback_POI_TYPE", "count"])
    unmatched_df.to_csv(unmatched_path, index=False)

    print(f"\nSaved global summary: {summary_path}")
    print(f"Saved unmatched cases: {unmatched_path}")


if __name__ == "__main__":
    main()
