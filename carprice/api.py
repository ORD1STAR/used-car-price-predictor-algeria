"""FastAPI backend: prediction endpoint, form metadata and the static web page."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from carprice.catalog import CATALOG, FUELS, GEARBOXES, brands, models_of
from carprice.explain import explain
from carprice.model import PriceModel
from carprice.similar import SimilarIndex
from carprice.synth import WILAYA_EFFECT
from carprice.train import DEFAULT_MODEL, listings_path_for, train
from carprice.verdict import verdict

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class CarInput(BaseModel):
    brand: str
    model: str
    year: int = Field(ge=1980, le=2026)
    mileage: int = Field(ge=0, le=1_000_000)
    wilaya: str
    fuel: str = "essence"
    gearbox: str = "manuelle"
    price: int | None = Field(default=None, gt=0)


class VerdictOut(BaseModel):
    label: str
    gap: float
    message: str


class Factor(BaseModel):
    feature: str
    label: str
    impact_da: int


class Prediction(BaseModel):
    predicted_price: int
    low: int
    high: int
    verdict: VerdictOut | None = None
    factors: list[Factor] = []


def load_model(path: Path) -> tuple[PriceModel, SimilarIndex]:
    if not path.exists() or not listings_path_for(path).exists():
        train(model_path=path)
    return PriceModel.load(path), SimilarIndex.load(listings_path_for(path))


def create_app(model_path: str | Path | None = None) -> FastAPI:
    model_path = Path(model_path or os.environ.get("CARPRICE_MODEL", DEFAULT_MODEL))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model, app.state.similar = load_model(model_path)
        yield

    app = FastAPI(title="Used-car price predictor (Algeria)", lifespan=lifespan)

    @app.get("/meta")
    def meta() -> dict:
        return {
            "brands": {b: models_of(b) for b in brands()},
            "wilayas": sorted(WILAYA_EFFECT),
            "fuels": list(FUELS),
            "gearboxes": list(GEARBOXES),
        }

    @app.post("/predict", response_model=Prediction)
    def predict(car: CarInput) -> Prediction:
        if car.model not in CATALOG.get(car.brand, {}):
            raise HTTPException(422, f"unknown brand/model: {car.brand} {car.model}")
        row = pd.DataFrame([car.model_dump()])
        low, mid, high = (float(v[0]) for v in app.state.model.predict_range(row))
        result = Prediction(
            predicted_price=int(round(mid, -4)), low=int(round(low, -4)), high=int(round(high, -4))
        )
        if car.price:
            result.verdict = VerdictOut(**verdict(car.price, mid, low, high).to_dict())
        result.factors = [
            Factor(feature=f["feature"], label=f["label"], impact_da=round(f["impact_da"]))
            for f in explain(app.state.model, row)[0]["top"]
        ]
        return result

    @app.get("/similar")
    def similar(
        brand: str,
        model: str,
        year: int = Query(ge=1980, le=2026),
        mileage: int = Query(ge=0),
        fuel: str | None = None,
        limit: int = Query(20, ge=1, le=20),
    ) -> dict:
        nearest, level = app.state.similar.query(brand, model, year, mileage, fuel, k=limit)
        return {
            "level": level,
            "listings": nearest.drop(columns="distance", errors="ignore").to_dict("records"),
        }

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app
