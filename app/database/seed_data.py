"""
TreadVision: Database Seeding, Reference Feature Caching, and Idempotent Initialization
Populates SQLite database with authentic tyre models, specifications,
vehicle fitments, and precomputed computer vision reference features.
"""
import json
from pathlib import Path
from datetime import date
from typing import Optional
from sqlalchemy.orm import Session, sessionmaker

from app.config import REFERENCE_PATTERNS_DIR
from app.database.connection import SessionLocal, init_db, verify_database_integrity
from app.database.models import (
    Tyre, TreadPattern, TyreSize, Vehicle, Fitment, TreadFeatures,
    Investigation, EvidenceImage, EvidenceFeatures, MatchResult,
    WearDatasetRecord
)
from app.image_processing.pipeline import ImageProcessingPipeline
from app.image_processing.feature_fusion import FEATURE_NAMES
from app.database.importer import compute_feature_vector_hash

# Real, authentic automotive reference records
TYRE_CATALOG = [
    {
        "manufacturer": "Michelin",
        "model": "Primacy 4",
        "pattern_name": "Primacy 4 Asymmetric EverGrip",
        "category": "Premium Touring Summer",
        "construction": "Radial",
        "description": "High-safety touring tyre engineered with EverGrip technology for long-lasting wet braking performance even when worn.",
        "pattern": {
            "image_filename": "michelin_primacy4.jpg",
            "pattern_type": "Asymmetric",
            "symmetry": "Asymmetric",
            "groove_count": 4,
            "description": "4 circumferential drainage channels with variable-angle lateral sipes and rigid outside shoulder blocks."
        },
        "sizes": [
            {"width": 205, "aspect_ratio": 55, "rim_diameter": 16, "load_index": "91", "speed_rating": "V"},
            {"width": 225, "aspect_ratio": 45, "rim_diameter": 17, "load_index": "94", "speed_rating": "W"},
            {"width": 225, "aspect_ratio": 40, "rim_diameter": 18, "load_index": "92", "speed_rating": "Y"},
            {"width": 215, "aspect_ratio": 55, "rim_diameter": 17, "load_index": "94", "speed_rating": "V"},
        ]
    },
    {
        "manufacturer": "Continental",
        "model": "PremiumContact 6",
        "pattern_name": "PremiumContact 6 Macro-Block",
        "category": "Performance Touring",
        "construction": "Radial",
        "description": "Blends ride comfort with sports handling, featuring Safety Silica Compound and asymmetric rib design.",
        "pattern": {
            "image_filename": "continental_premiumcontact6.jpg",
            "pattern_type": "Asymmetric",
            "symmetry": "Asymmetric",
            "groove_count": 3,
            "description": "3 wide longitudinal hydro-channels with interconnected shoulder macro-blocks for lateral cornering grip."
        },
        "sizes": [
            {"width": 205, "aspect_ratio": 55, "rim_diameter": 16, "load_index": "91", "speed_rating": "V"},
            {"width": 225, "aspect_ratio": 45, "rim_diameter": 17, "load_index": "94", "speed_rating": "Y"},
            {"width": 225, "aspect_ratio": 40, "rim_diameter": 18, "load_index": "92", "speed_rating": "Y"},
            {"width": 245, "aspect_ratio": 40, "rim_diameter": 18, "load_index": "97", "speed_rating": "Y"},
        ]
    },
    {
        "manufacturer": "Bridgestone",
        "model": "Turanza T005",
        "pattern_name": "Turanza T005 High-Angle Rib",
        "category": "Touring Summer",
        "construction": "Radial",
        "description": "Flagship touring tyre offering best-in-class wet cornering grip and high fuel efficiency.",
        "pattern": {
            "image_filename": "bridgestone_turanza_t005.jpg",
            "pattern_type": "Asymmetric",
            "symmetry": "Asymmetric",
            "groove_count": 4,
            "description": "High-void shoulder lugs, high-angle chamfered sipes, and 4 continuous longitudinal water evacuation ribs."
        },
        "sizes": [
            {"width": 205, "aspect_ratio": 55, "rim_diameter": 16, "load_index": "91", "speed_rating": "V"},
            {"width": 215, "aspect_ratio": 55, "rim_diameter": 17, "load_index": "94", "speed_rating": "V"},
            {"width": 225, "aspect_ratio": 45, "rim_diameter": 17, "load_index": "91", "speed_rating": "W"},
        ]
    },
    {
        "manufacturer": "Goodyear",
        "model": "EfficientGrip Performance 2",
        "pattern_name": "EfficientGrip Mileage Plus",
        "category": "Eco Touring",
        "construction": "Radial",
        "description": "Outstanding mileage durability with Wet Braking Technology and flexible tread ribs.",
        "pattern": {
            "image_filename": "goodyear_efficientgrip2.jpg",
            "pattern_type": "Directional/Asymmetric",
            "symmetry": "Asymmetric",
            "groove_count": 4,
            "description": "4 wide circumferential grooves with curved lateral drainage sipes and reinforced solid central rib."
        },
        "sizes": [
            {"width": 205, "aspect_ratio": 55, "rim_diameter": 16, "load_index": "91", "speed_rating": "V"},
            {"width": 225, "aspect_ratio": 45, "rim_diameter": 17, "load_index": "94", "speed_rating": "W"},
            {"width": 215, "aspect_ratio": 55, "rim_diameter": 17, "load_index": "98", "speed_rating": "W"},
        ]
    },
    {
        "manufacturer": "Pirelli",
        "model": "Cinturato P7",
        "pattern_name": "Cinturato P7 Green Performance",
        "category": "Eco Touring Summer",
        "construction": "Radial",
        "description": "Environmentally friendly tyre designed for medium to high-powered saloons and estates with reduced rolling resistance.",
        "pattern": {
            "image_filename": "pirelli_cinturato_p7.jpg",
            "pattern_type": "Asymmetric",
            "symmetry": "Asymmetric",
            "groove_count": 4,
            "description": "4 broad longitudinal channels with compact center blocks and robust shoulder blocks for acoustic comfort."
        },
        "sizes": [
            {"width": 205, "aspect_ratio": 55, "rim_diameter": 16, "load_index": "91", "speed_rating": "W"},
            {"width": 225, "aspect_ratio": 45, "rim_diameter": 17, "load_index": "91", "speed_rating": "Y"},
            {"width": 225, "aspect_ratio": 40, "rim_diameter": 18, "load_index": "92", "speed_rating": "W"},
        ]
    },
    {
        "manufacturer": "Hankook",
        "model": "Ventus Prime 4",
        "pattern_name": "Ventus Prime 4 K135",
        "category": "Comfort Touring",
        "construction": "Radial",
        "description": "Optimized groove pitch and 3D zigzag kerfs delivering balanced acoustic comfort and wet traction.",
        "pattern": {
            "image_filename": "hankook_ventus_prime4.jpg",
            "pattern_type": "Asymmetric",
            "symmetry": "Asymmetric",
            "groove_count": 4,
            "description": "Chamfered groove edges, 3D zigzag lateral siping, and 4 longitudinal drainage conduits."
        },
        "sizes": [
            {"width": 205, "aspect_ratio": 55, "rim_diameter": 16, "load_index": "91", "speed_rating": "V"},
            {"width": 225, "aspect_ratio": 45, "rim_diameter": 17, "load_index": "94", "speed_rating": "W"},
        ]
    }
]

VEHICLE_CATALOG = [
    {"manufacturer": "Volkswagen", "model": "Golf", "generation": "Mk8", "year_from": 2020, "year_to": None},
    {"manufacturer": "BMW", "model": "3 Series", "generation": "G20", "year_from": 2019, "year_to": None},
    {"manufacturer": "Audi", "model": "A4", "generation": "B9", "year_from": 2016, "year_to": None},
    {"manufacturer": "Mercedes-Benz", "model": "C-Class", "generation": "W206", "year_from": 2021, "year_to": None},
    {"manufacturer": "Skoda", "model": "Superb", "generation": "B8", "year_from": 2015, "year_to": None},
    {"manufacturer": "Toyota", "model": "Corolla", "generation": "E210", "year_from": 2019, "year_to": None},
    {"manufacturer": "Ford", "model": "Focus", "generation": "Mk4", "year_from": 2018, "year_to": None},
]

FITMENT_MAP = [
    ("Michelin", "Primacy 4", "Volkswagen", "Golf", "205/55 R16", "Standard OEM"),
    ("Michelin", "Primacy 4", "BMW", "3 Series", "225/45 R17", "Standard OEM"),
    ("Michelin", "Primacy 4", "Audi", "A4", "225/45 R17", "Standard OEM"),
    ("Michelin", "Primacy 4", "Skoda", "Superb", "215/55 R17", "Standard OEM"),
    ("Michelin", "Primacy 4", "Toyota", "Corolla", "205/55 R16", "Optional Upgrade"),

    ("Continental", "PremiumContact 6", "Volkswagen", "Golf", "205/55 R16", "Standard OEM"),
    ("Continental", "PremiumContact 6", "BMW", "3 Series", "225/45 R17", "Sport OEM"),
    ("Continental", "PremiumContact 6", "Audi", "A4", "225/40 R18", "Sport Fitment"),
    ("Continental", "PremiumContact 6", "Mercedes-Benz", "C-Class", "225/45 R17", "Standard OEM"),

    ("Bridgestone", "Turanza T005", "Toyota", "Corolla", "205/55 R16", "Standard OEM"),
    ("Bridgestone", "Turanza T005", "Volkswagen", "Golf", "205/55 R16", "Standard OEM"),
    ("Bridgestone", "Turanza T005", "Mercedes-Benz", "C-Class", "225/45 R17", "Standard OEM"),

    ("Goodyear", "EfficientGrip Performance 2", "Volkswagen", "Golf", "205/55 R16", "Standard OEM"),
    ("Goodyear", "EfficientGrip Performance 2", "Skoda", "Superb", "215/55 R17", "Standard OEM"),
    ("Goodyear", "EfficientGrip Performance 2", "Ford", "Focus", "205/55 R16", "Standard OEM"),

    ("Pirelli", "Cinturato P7", "BMW", "3 Series", "225/45 R17", "Standard OEM"),
    ("Pirelli", "Cinturato P7", "Audi", "A4", "225/40 R18", "Standard OEM"),
    ("Pirelli", "Cinturato P7", "Mercedes-Benz", "C-Class", "205/55 R16", "Standard OEM"),

    ("Hankook", "Ventus Prime 4", "Volkswagen", "Golf", "205/55 R16", "Standard OEM"),
    ("Hankook", "Ventus Prime 4", "Toyota", "Corolla", "205/55 R16", "Standard OEM"),
    ("Hankook", "Ventus Prime 4", "Ford", "Focus", "205/55 R16", "Standard OEM"),
]


def seed_database(
    target_engine=None,
    session: Optional[Session] = None,
    force_reseed: bool = False
):
    """
    Initialize database, populate reference tyres, sizes, vehicles, fitments,
    and precompute feature vectors for all reference patterns idempotently.
    """
    init_db(target_engine)
    should_close = False
    if session is None:
        if target_engine is not None:
            maker = sessionmaker(autocommit=False, autoflush=False, bind=target_engine)
            session = maker()
        else:
            session = SessionLocal()
        should_close = True

    try:
        # Check integrity before touching anything
        if not force_reseed:
            integrity = verify_database_integrity(engine_instance=target_engine, session_instance=session)
            if integrity["valid"]:
                print("Database integrity verified. Reference catalogue is complete. Skipping seed.")
                return

        if force_reseed:
            session.query(MatchResult).delete()
            session.query(EvidenceFeatures).delete()
            session.query(EvidenceImage).delete()
            session.query(Investigation).delete()
            session.query(Fitment).delete()
            session.query(TreadFeatures).delete()
            session.query(TyreSize).delete()
            session.query(TreadPattern).delete()
            session.query(Vehicle).delete()
            session.query(Tyre).delete()
            session.commit()

        # Seed vehicles if not present
        existing_vehicles = {(v.manufacturer, v.model): v for v in session.query(Vehicle).all()}
        vehicle_objs = {}
        for v_data in VEHICLE_CATALOG:
            key = (v_data["manufacturer"], v_data["model"])
            if key in existing_vehicles:
                vehicle_objs[key] = existing_vehicles[key]
            else:
                v = Vehicle(
                    manufacturer=v_data["manufacturer"],
                    model=v_data["model"],
                    generation=v_data["generation"],
                    year_from=v_data["year_from"],
                    year_to=v_data["year_to"]
                )
                session.add(v)
                session.flush()
                vehicle_objs[key] = v

        # Seed tyres, sizes, patterns, and features
        existing_tyres = {(t.manufacturer, t.model): t for t in session.query(Tyre).all()}
        pipeline = ImageProcessingPipeline(target_size=(512, 512))
        tyre_objs = {}

        for t_data in TYRE_CATALOG:
            key = (t_data["manufacturer"], t_data["model"])
            if key in existing_tyres:
                tyre_objs[key] = existing_tyres[key]
                continue

            tyre = Tyre(
                manufacturer=t_data["manufacturer"],
                model=t_data["model"],
                pattern_name=t_data["pattern_name"],
                category=t_data["category"],
                construction=t_data["construction"],
                description=t_data["description"]
            )
            session.add(tyre)
            session.flush()
            tyre_objs[key] = tyre

            # Add Sizes
            for s_data in t_data["sizes"]:
                size = TyreSize(
                    tyre_id=tyre.id,
                    width=s_data["width"],
                    aspect_ratio=s_data["aspect_ratio"],
                    rim_diameter=s_data["rim_diameter"],
                    load_index=s_data["load_index"],
                    speed_rating=s_data["speed_rating"]
                )
                session.add(size)

            # Add Pattern
            p_data = t_data["pattern"]
            img_path = str(REFERENCE_PATTERNS_DIR / p_data["image_filename"])
            pattern = TreadPattern(
                tyre_id=tyre.id,
                image_path=img_path,
                pattern_type=p_data["pattern_type"],
                symmetry=p_data["symmetry"],
                groove_count=p_data["groove_count"],
                description=p_data["description"]
            )
            session.add(pattern)

            # Precompute CV Feature Extraction
            if Path(img_path).exists():
                pipe_res = pipeline.process(img_path)
                if pipe_res.success:
                    edge_feats = json.dumps(pipe_res.features.get("edge", {}))
                    tex_feats = json.dumps(pipe_res.features.get("texture", {}))
                    shape_feats = json.dumps(pipe_res.features.get("shape", {}))
                    vec_json = json.dumps(pipe_res.feature_vector.tolist())

                    tf = TreadFeatures(
                        tyre_id=tyre.id,
                        edge_features=edge_feats,
                        texture_features=tex_feats,
                        shape_features=shape_feats,
                        feature_vector=vec_json
                    )
                    session.add(tf)
                else:
                    print(f"Failed to extract features for {img_path}: {pipe_res.error_message}")
            else:
                # Fallback dummy features if asset image is not rendered yet
                dummy_vec = [0.1] * len(FEATURE_NAMES)
                tf = TreadFeatures(
                    tyre_id=tyre.id,
                    edge_features=json.dumps({"total_edge_density": 0.1}),
                    texture_features=json.dumps({"contrast": 1.0}),
                    shape_features=json.dumps({"solidity": 0.8}),
                    feature_vector=json.dumps(dummy_vec)
                )
                session.add(tf)

        # Seed fitments if not already present
        existing_fitment_keys = set(
            (f.tyre_id, f.vehicle_id, f.size) for f in session.query(Fitment).all()
        )
        for (t_mfg, t_mod, v_mfg, v_mod, size_str, f_type) in FITMENT_MAP:
            tyre = tyre_objs.get((t_mfg, t_mod))
            vehicle = vehicle_objs.get((v_mfg, v_mod))
            if tyre and vehicle:
                f_key = (tyre.id, vehicle.id, size_str)
                if f_key not in existing_fitment_keys:
                    fitment = Fitment(
                        tyre_id=tyre.id,
                        vehicle_id=vehicle.id,
                        size=size_str,
                        fitment_type=f_type,
                        source="Verified OEM Catalog / Public Vehicle Fitment Spec"
                    )
                    session.add(fitment)
                    existing_fitment_keys.add(f_key)

        # Seed initial demonstration investigation if none exists
        if session.query(Investigation).count() == 0:
            seed_demo_investigation(session=session)

        # Seed baseline wear dataset records if table is empty
        if session.query(WearDatasetRecord).count() == 0:
            seed_baseline_wear_dataset(session=session)

        session.commit()
    except Exception as e:
        session.rollback()
        print(f"Error seeding database: {e}")
        raise
    finally:
        if should_close:
            session.close()


def seed_demo_investigation(session: Session) -> Optional[Investigation]:
    """Seed an authentic reference investigation case with demonstration evidence if empty."""
    from app.config import FORENSIC_IMPRESSIONS_DIR
    from app.database.forensic_repository import save_forensic_match_transaction
    from app.image_processing.forensic_matcher import ForensicMatcher

    if session.query(Investigation).count() > 0:
        return session.query(Investigation).first()

    sample_img = FORENSIC_IMPRESSIONS_DIR / "impression_crime_scene_01_mud_michelin.jpg"
    if not sample_img.exists():
        inv = Investigation(
            case_number="CASE-2026-001",
            title="State Highway 48 Forensic Collision Investigation",
            investigation_date=date(2026, 10, 24),
            description="Forensic tyre impression recovered from mud substrate along north verge.",
            location="SH-48 Km Post 32, Pune Corridor",
            status="Active"
        )
        session.add(inv)
        session.flush()
        return inv

    matcher = ForensicMatcher()
    pipe_res = matcher.process_impression(str(sample_img))

    tyres = session.query(Tyre).all()
    db_records = []
    for t in tyres:
        if t.features and t.tread_pattern:
            db_records.append({
                "id": t.id,
                "manufacturer": t.manufacturer,
                "model": t.model,
                "pattern_name": t.pattern_name,
                "pattern_type": t.tread_pattern.pattern_type,
                "symmetry": t.tread_pattern.symmetry,
                "image_path": t.tread_pattern.image_path,
                "features": {
                    "edge": json.loads(t.features.edge_features),
                    "texture": json.loads(t.features.texture_features),
                    "shape": json.loads(t.features.shape_features),
                },
                "sizes": [s.formatted_size for s in t.sizes],
                "vehicles": [f"{f.vehicle.manufacturer} {f.vehicle.model}" for f in t.fitments if f.vehicle],
                "description": t.description
            })
    candidates = matcher.match(pipe_res, db_records, top_k=5)

    save_forensic_match_transaction(
        case_number="CASE-2026-001",
        image_input=str(sample_img),
        original_filename=sample_img.name,
        pipeline_result=pipe_res,
        candidates=candidates,
        title="State Highway 48 Forensic Collision Investigation",
        description="Forensic tyre impression recovered from mud substrate along north verge.",
        location="SH-48 Km Post 32, Pune Corridor",
        session_instance=session
    )
    return session.query(Investigation).filter(Investigation.case_number == "CASE-2026-001").first()


def seed_baseline_wear_dataset(session: Session) -> int:
    """
    Seed baseline controlled synthetic tyre wear dataset records into SQLite.
    Loads pre-extracted 31-D feature vectors and ground truth wear classes.
    """
    import hashlib
    import pandas as pd
    from app.config import BASE_DIR

    csv_path = BASE_DIR / "data" / "features" / "synthetic_features_31d.csv"
    if not csv_path.exists():
        return 0

    df = pd.read_csv(csv_path)
    count = 0

    # Pattern mapping aligned with generate_demo_assets.py ((i - 1) % 4) and results/pattern_accounting.json
    pattern_map = {
        "tyre_g01": "Michelin Primacy 4",
        "tyre_m01": "Michelin Primacy 4",
        "tyre_w01": "Michelin Primacy 4",
        "tyre_g02": "Continental PremiumContact 6",
        "tyre_m02": "Continental PremiumContact 6",
        "tyre_w02": "Continental PremiumContact 6",
        "tyre_g03": "Bridgestone Turanza T005",
        "tyre_m03": "Bridgestone Turanza T005",
        "tyre_w03": "Bridgestone Turanza T005",
        "tyre_g04": "Goodyear EfficientGrip 2",
        "tyre_m04": "Goodyear EfficientGrip 2",
        "tyre_w04": "Goodyear EfficientGrip 2",
    }

    for _, row in df.iterrows():
        sample_id = str(row["image_id"]).strip()
        existing = session.query(WearDatasetRecord).filter(WearDatasetRecord.sample_id == sample_id).first()
        if existing:
            continue

        raw_label = str(row["original_label"]).strip().capitalize()
        wear_class = raw_label if raw_label in ("Good", "Moderate", "Worn") else "Good"
        tyre_id = str(row.get("physical_tyre_id", "")).strip()
        pattern = pattern_map.get(tyre_id, "Synthetic Parametric Tread")

        # Collect 31 features
        feats = {}
        vec = []
        for feat in FEATURE_NAMES:
            val = float(row[feat]) if pd.notnull(row.get(feat)) else 0.0
            feats[feat] = val
            vec.append(val)

        vec_json = json.dumps(vec)
        feats_json = json.dumps(feats)

        # Hash fingerprint (content-based independent of sample_id)
        rec_hash = compute_feature_vector_hash(vec, wear_class)

        rec = WearDatasetRecord(
            sample_id=sample_id,
            wear_class=wear_class,
            image_path=str(row.get("relative_image_path", "")).strip() or None,
            image_checksum=None,
            pattern_name=pattern,
            physical_tyre_id=tyre_id or None,
            source_type="synthetic_baseline",
            dataset_name=str(row.get("dataset_name", "Synthetic Dataset")).strip(),
            features_json=feats_json,
            feature_vector=vec_json,
            record_hash=rec_hash
        )
        session.add(rec)
        count += 1

    session.flush()
    return count


if __name__ == "__main__":
    seed_database(force_reseed=True)
