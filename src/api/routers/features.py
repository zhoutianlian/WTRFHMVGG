"""
Features router for the API.
Provides endpoints for accessing feature data.
"""

from datetime import datetime, timedelta
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Depends, Query
from pydantic import BaseModel
import pandas as pd
from sqlalchemy import text

from ...database.schema import get_engine

router = APIRouter()

class FeatureData(BaseModel):
    timestamp: datetime
    value: float

class FeatureResponse(BaseModel):
    feature_name: str
    data: List[FeatureData]
    count: int

def get_db_engine():
    return get_engine()

@router.get("/list")
async def list_features(engine=Depends(get_db_engine)):
    """Get list of available features"""
    try:
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT DISTINCT feature_name, 
                       COUNT(*) as data_points,
                       MIN(timestamp) as earliest,
                       MAX(timestamp) as latest
                FROM features 
                GROUP BY feature_name
                ORDER BY feature_name
            """))
            
            features = []
            for row in result:
                features.append({
                    "name": row[0],
                    "data_points": int(row[1]),
                    "earliest": row[2].isoformat() if row[2] else None,
                    "latest": row[3].isoformat() if row[3] else None
                })
            
            return {"features": features}
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list features: {str(e)}")

@router.get("/{feature_name}", response_model=FeatureResponse)
async def get_feature_data(
    feature_name: str,
    hours: int = Query(default=24, ge=1, le=168),  # 1 hour to 1 week
    limit: int = Query(default=1000, ge=1, le=10000),
    engine=Depends(get_db_engine)
):
    """Get historical data for a specific feature"""
    try:
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT timestamp, value 
                FROM features
                WHERE feature_name = :feature_name
                AND timestamp >= :cutoff_time
                ORDER BY timestamp DESC
                LIMIT :limit
            """), {
                'feature_name': feature_name,
                'cutoff_time': cutoff_time,
                'limit': limit
            })
            
            data = []
            for row in result:
                data.append(FeatureData(
                    timestamp=row[0],
                    value=float(row[1])
                ))
            
            if not data:
                raise HTTPException(status_code=404, detail=f"No data found for feature: {feature_name}")
            
            return FeatureResponse(
                feature_name=feature_name,
                data=data,
                count=len(data)
            )
            
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get feature data: {str(e)}")

@router.get("/latest/all")
async def get_latest_features(engine=Depends(get_db_engine)):
    """Get the latest values for all features"""
    try:
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT DISTINCT ON (feature_name) 
                    feature_name, value, timestamp
                FROM features
                ORDER BY feature_name, timestamp DESC
            """))
            
            features = {}
            for row in result:
                features[row[0]] = {
                    "value": float(row[1]),
                    "timestamp": row[2].isoformat()
                }
            
            return {"features": features, "count": len(features)}
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get latest features: {str(e)}")

@router.get("/latest/{feature_name}")
async def get_latest_feature_value(
    feature_name: str,
    engine=Depends(get_db_engine)
):
    """Get the latest value for a specific feature"""
    try:
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT value, timestamp 
                FROM features
                WHERE feature_name = :feature_name
                ORDER BY timestamp DESC
                LIMIT 1
            """), {'feature_name': feature_name})
            
            row = result.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f"Feature not found: {feature_name}")
            
            return {
                "feature_name": feature_name,
                "value": float(row[0]),
                "timestamp": row[1].isoformat()
            }
            
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get latest feature value: {str(e)}")

@router.get("/category/{category_name}")
async def get_feature_category(
    category_name: str,
    hours: int = Query(default=720, ge=1, le=8760),
    limit: int = Query(default=1000, ge=1, le=10000),
    engine=Depends(get_db_engine)
):
    """Get all features for a specific category with their latest data"""
    try:
        # Load category configuration
        import json
        from pathlib import Path
        
        config_path = Path(__file__).parent.parent.parent.parent / 'config' / 'feature_categories.json'
        
        if not config_path.exists():
            raise HTTPException(status_code=404, detail="Feature categories configuration not found")
        
        with open(config_path) as f:
            categories = json.load(f)
        
        if category_name not in categories:
            raise HTTPException(status_code=404, detail=f"Category not found: {category_name}")
        
        category_info = categories[category_name]
        feature_names = category_info.get('features', [])
        
        if not feature_names:
            return {
                "category": category_name,
                "info": category_info,
                "features": {},
                "count": 0,
                "last_updated": None
            }
        
        # Get data for all features in category
        cutoff_time = datetime.now() - timedelta(hours=hours)
        features_data = {}
        latest_update = None
        
        with engine.connect() as conn:
            for feature_name in feature_names:
                # Get feature data
                result = conn.execute(text("""
                    SELECT timestamp, value 
                    FROM features
                    WHERE feature_name = :feature_name
                    AND timestamp >= :cutoff_time
                    ORDER BY timestamp DESC
                    LIMIT :limit
                """), {
                    'feature_name': feature_name,
                    'cutoff_time': cutoff_time,
                    'limit': limit
                })
                
                data = []
                for row in result:
                    data.append({
                        "timestamp": row[0].isoformat(),
                        "value": float(row[1])
                    })
                    
                    # Track latest timestamp
                    if not latest_update or row[0] > latest_update:
                        latest_update = row[0]
                
                if data:
                    features_data[feature_name] = {
                        "data": data,
                        "count": len(data),
                        "latest_value": data[0]["value"] if data else None,
                        "latest_timestamp": data[0]["timestamp"] if data else None
                    }
        
        return {
            "category": category_name,
            "info": category_info,
            "features": features_data,
            "count": len(features_data),
            "last_updated": latest_update.isoformat() if latest_update else None
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get category data: {str(e)}")

@router.get("/categories/list")
async def list_categories():
    """Get list of available feature categories"""
    try:
        import json
        from pathlib import Path
        
        config_path = Path(__file__).parent.parent.parent.parent / 'config' / 'feature_categories.json'
        
        if not config_path.exists():
            raise HTTPException(status_code=404, detail="Feature categories configuration not found")
        
        with open(config_path) as f:
            categories = json.load(f)
        
        # Return simplified category info
        category_list = []
        for name, info in categories.items():
            category_list.append({
                "name": name,
                "title": info.get("title", name.title()),
                "icon": info.get("icon", "📊"),
                "description": info.get("description", ""),
                "color": info.get("color", "#666666"),
                "feature_count": len(info.get("features", []))
            })
        
        return {
            "categories": category_list,
            "count": len(category_list)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list categories: {str(e)}")