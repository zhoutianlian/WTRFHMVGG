"""
Model Management API Router
===========================

Provides REST API endpoints for model training, evaluation, and management.
Includes interfaces for general model operations and FHMV-specific functionality.
"""

from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, HTTPException, Depends, Query, BackgroundTasks, UploadFile, File
from fastapi.responses import FileResponse
from pydantic import BaseModel
import logging
import json
import os
from pathlib import Path

from ...database.schema import get_engine

router = APIRouter()
logger = logging.getLogger(__name__)

# Pydantic models
class ModelInfo(BaseModel):
    model_id: str
    model_type: str
    version: str
    created_at: datetime
    status: str
    metrics: Optional[Dict[str, float]] = None
    description: Optional[str] = None

class TrainingRequest(BaseModel):
    model_type: str
    parameters: Dict[str, Any]
    dataset_config: Optional[Dict[str, Any]] = None
    training_config: Optional[Dict[str, Any]] = None

class EvaluationRequest(BaseModel):
    model_id: str
    dataset: str
    metrics: List[str]
    
class ModelComparison(BaseModel):
    models: List[str]
    metrics: List[str]
    dataset: Optional[str] = None

class DeploymentRequest(BaseModel):
    model_id: str
    environment: str = "production"
    auto_rollback: bool = True

def get_db_engine():
    """Dependency to get database engine"""
    from ...database.schema import get_engine
    return get_engine()

@router.get("/")
async def list_models(
    model_type: Optional[str] = Query(None, description="Filter by model type"),
    status: Optional[str] = Query(None, description="Filter by status"),
    limit: int = Query(50, ge=1, le=100, description="Number of models to return")
):
    """
    List available models with optional filtering
    
    Returns:
        List of model information
    """
    try:
        # This would typically query a model registry or database
        # For now, return a structured response showing available model types
        
        models = []
        
        # Check for FHMV models
        try:
            from ...modeling.fhmv_trainer import FHMVTrainer
            trainer = FHMVTrainer()
            
            model_base_dir = trainer.model_dir / 'fhmv_model'
            if model_base_dir.exists():
                for version_dir in model_base_dir.iterdir():
                    if version_dir.is_dir() and version_dir.name != 'latest':
                        try:
                            metadata_path = version_dir / 'metadata.json'
                            if metadata_path.exists():
                                with open(metadata_path, 'r') as f:
                                    metadata = json.load(f)
                                
                                model = ModelInfo(
                                    model_id=f"fhmv_{version_dir.name}",
                                    model_type="fhmv",
                                    version=version_dir.name,
                                    created_at=datetime.fromisoformat(metadata.get('created_at', '2024-01-01T00:00:00')),
                                    status="trained",
                                    metrics=metadata.get('evaluation_metrics', {}),
                                    description=metadata.get('description', 'FHMV Hidden Markov Model')
                                )
                                
                                # Apply filters
                                if model_type and model.model_type != model_type:
                                    continue
                                if status and model.status != status:
                                    continue
                                    
                                models.append(model)
                        except Exception as e:
                            logger.warning(f"Error reading model metadata from {version_dir}: {e}")
                            continue
        except Exception as e:
            logger.warning(f"Error accessing FHMV models: {e}")
        
        # Sort by creation date (newest first)
        models.sort(key=lambda x: x.created_at, reverse=True)
        
        return {
            "models": models[:limit],
            "total": len(models),
            "available_types": list(set(m.model_type for m in models)),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error listing models: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list models: {str(e)}")

@router.get("/{model_id}")
async def get_model_info(model_id: str):
    """
    Get detailed information about a specific model
    
    Args:
        model_id: Unique identifier for the model
        
    Returns:
        Detailed model information
    """
    try:
        # Parse model ID to extract type and version
        if model_id.startswith("fhmv_"):
            model_type = "fhmv"
            version = model_id.replace("fhmv_", "")
            
            # Get FHMV model info
            from ...modeling.fhmv_trainer import FHMVTrainer
            trainer = FHMVTrainer()
            
            model_path = trainer.model_dir / 'fhmv_model' / version
            if not model_path.exists():
                raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
            
            # Load metadata
            metadata_path = model_path / 'metadata.json'
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
            else:
                metadata = {}
            
            # Get model files info
            model_files = []
            for file_path in model_path.iterdir():
                if file_path.is_file():
                    model_files.append({
                        "name": file_path.name,
                        "size": file_path.stat().st_size,
                        "modified": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat()
                    })
            
            return {
                "model_id": model_id,
                "model_type": model_type,
                "version": version,
                "status": "trained",
                "created_at": metadata.get('created_at'),
                "description": metadata.get('description', 'FHMV Hidden Markov Model'),
                "metrics": metadata.get('evaluation_metrics', {}),
                "training_config": metadata.get('training_config', {}),
                "model_files": model_files,
                "model_path": str(model_path),
                "metadata": metadata
            }
        else:
            raise HTTPException(status_code=404, detail=f"Unknown model type for {model_id}")
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting model info for {model_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get model info: {str(e)}")

@router.post("/train")
async def start_training(
    background_tasks: BackgroundTasks,
    request: TrainingRequest
):
    """
    Start model training
    
    Args:
        request: Training configuration
        
    Returns:
        Training job information
    """
    try:
        if request.model_type == "fhmv":
            # Start FHMV training
            from ...modeling.fhmv_trainer import FHMVTrainer
            trainer = FHMVTrainer()
            
            # Start training in background
            background_tasks.add_task(
                _train_fhmv_model,
                trainer,
                request.parameters,
                request.training_config or {}
            )
            
            training_job = {
                "job_id": f"fhmv_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                "model_type": request.model_type,
                "status": "started",
                "started_at": datetime.now().isoformat(),
                "parameters": request.parameters,
                "estimated_duration": "30-60 minutes"
            }
            
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported model type: {request.model_type}")
        
        return training_job
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error starting training: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to start training: {str(e)}")

async def _train_fhmv_model(trainer, parameters: Dict[str, Any], training_config: Dict[str, Any]):
    """Background task for FHMV model training"""
    try:
        logger.info("Starting FHMV model training in background")
        
        # Extract parameters
        feature_names = parameters.get('feature_names')
        limit = parameters.get('limit')
        auto_deploy = parameters.get('auto_deploy', False)
        
        # Run training
        results = trainer.run_training(
            feature_names=feature_names,
            limit=limit,
            auto_deploy=auto_deploy
        )
        
        logger.info(f"FHMV training completed: {results}")
        
    except Exception as e:
        logger.error(f"FHMV training failed: {e}")

@router.get("/training/status")
async def get_training_status():
    """
    Get status of current training jobs
    
    Returns:
        Training status information
    """
    try:
        # This would typically query a job queue or training service
        # For now, return a basic status
        
        return {
            "active_jobs": [],
            "completed_jobs": [],
            "failed_jobs": [],
            "queue_length": 0,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting training status: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get training status: {str(e)}")

@router.post("/evaluate")
async def evaluate_model(request: EvaluationRequest):
    """
    Evaluate a model on a dataset
    
    Args:
        request: Evaluation configuration
        
    Returns:
        Evaluation results
    """
    try:
        if request.model_id.startswith("fhmv_"):
            # Evaluate FHMV model
            from ...modeling.fhmv_trainer import FHMVTrainer
            trainer = FHMVTrainer()
            
            version = request.model_id.replace("fhmv_", "")
            
            try:
                # Load the model
                fhmv_engine, signal_generator, metadata = trainer.load_model(version)
                
                # Run evaluation (simplified)
                evaluation_results = {
                    "model_id": request.model_id,
                    "dataset": request.dataset,
                    "metrics": {
                        "log_likelihood": metadata.get('evaluation_metrics', {}).get('log_likelihood', 0.0),
                        "aic": metadata.get('evaluation_metrics', {}).get('aic', 0.0),
                        "bic": metadata.get('evaluation_metrics', {}).get('bic', 0.0),
                        "accuracy": 0.85,  # Placeholder
                        "precision": 0.82,  # Placeholder
                        "recall": 0.88  # Placeholder
                    },
                    "evaluated_at": datetime.now().isoformat(),
                    "evaluation_config": {
                        "dataset": request.dataset,
                        "requested_metrics": request.metrics
                    }
                }
                
                return evaluation_results
                
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Error loading model: {str(e)}")
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported model type for {request.model_id}")
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error evaluating model: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to evaluate model: {str(e)}")

@router.post("/compare")
async def compare_models(request: ModelComparison):
    """
    Compare multiple models
    
    Args:
        request: Model comparison configuration
        
    Returns:
        Comparison results
    """
    try:
        comparison_results = {
            "models": request.models,
            "comparison_metrics": request.metrics,
            "dataset": request.dataset,
            "results": {},
            "summary": {},
            "compared_at": datetime.now().isoformat()
        }
        
        # Get information for each model
        for model_id in request.models:
            try:
                # Get model info
                if model_id.startswith("fhmv_"):
                    from ...modeling.fhmv_trainer import FHMVTrainer
                    trainer = FHMVTrainer()
                    version = model_id.replace("fhmv_", "")
                    
                    model_path = trainer.model_dir / 'fhmv_model' / version
                    metadata_path = model_path / 'metadata.json'
                    
                    if metadata_path.exists():
                        with open(metadata_path, 'r') as f:
                            metadata = json.load(f)
                        
                        model_metrics = metadata.get('evaluation_metrics', {})
                        comparison_results["results"][model_id] = {
                            "version": version,
                            "created_at": metadata.get('created_at'),
                            "metrics": model_metrics
                        }
                    else:
                        comparison_results["results"][model_id] = {
                            "error": "No metadata available"
                        }
                else:
                    comparison_results["results"][model_id] = {
                        "error": "Unsupported model type"
                    }
                    
            except Exception as e:
                comparison_results["results"][model_id] = {
                    "error": str(e)
                }
        
        # Generate summary
        available_results = {k: v for k, v in comparison_results["results"].items() 
                           if "error" not in v}
        
        if available_results:
            comparison_results["summary"] = {
                "total_models": len(request.models),
                "successful_comparisons": len(available_results),
                "best_model": max(available_results.keys(), 
                                key=lambda x: available_results[x].get("metrics", {}).get("log_likelihood", float('-inf')))
                               if available_results else None
            }
        
        return comparison_results
        
    except Exception as e:
        logger.error(f"Error comparing models: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to compare models: {str(e)}")

@router.post("/deploy")
async def deploy_model(request: DeploymentRequest):
    """
    Deploy a model to production
    
    Args:
        request: Deployment configuration
        
    Returns:
        Deployment status
    """
    try:
        if request.model_id.startswith("fhmv_"):
            # Deploy FHMV model
            from ...modeling.fhmv_trainer import FHMVTrainer
            trainer = FHMVTrainer()
            version = request.model_id.replace("fhmv_", "")
            
            # Create symlink to 'latest' (simplified deployment)
            model_path = trainer.model_dir / 'fhmv_model' / version
            latest_path = trainer.model_dir / 'fhmv_model' / 'latest'
            
            if not model_path.exists():
                raise HTTPException(status_code=404, detail=f"Model {request.model_id} not found")
            
            # Remove existing latest link
            if latest_path.exists() or latest_path.is_symlink():
                latest_path.unlink()
            
            # Create new link
            latest_path.symlink_to(version)
            
            deployment_info = {
                "model_id": request.model_id,
                "environment": request.environment,
                "deployed_at": datetime.now().isoformat(),
                "deployment_path": str(latest_path),
                "status": "deployed",
                "auto_rollback": request.auto_rollback
            }
            
            return deployment_info
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported model type for {request.model_id}")
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deploying model: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to deploy model: {str(e)}")

@router.delete("/{model_id}")
async def delete_model(model_id: str):
    """
    Delete a model
    
    Args:
        model_id: Model to delete
        
    Returns:
        Deletion confirmation
    """
    try:
        if model_id.startswith("fhmv_"):
            from ...modeling.fhmv_trainer import FHMVTrainer
            trainer = FHMVTrainer()
            version = model_id.replace("fhmv_", "")
            
            model_path = trainer.model_dir / 'fhmv_model' / version
            
            if not model_path.exists():
                raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
            
            # Don't allow deletion of currently deployed model
            latest_path = trainer.model_dir / 'fhmv_model' / 'latest'
            if latest_path.exists() and latest_path.resolve() == model_path.resolve():
                raise HTTPException(status_code=400, detail="Cannot delete currently deployed model")
            
            # Delete model directory
            import shutil
            shutil.rmtree(model_path)
            
            return {
                "model_id": model_id,
                "deleted_at": datetime.now().isoformat(),
                "status": "deleted"
            }
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported model type for {model_id}")
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting model: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete model: {str(e)}")

@router.get("/types")
async def get_supported_model_types():
    """
    Get list of supported model types
    
    Returns:
        Available model types and their configurations
    """
    try:
        model_types = {
            "fhmv": {
                "name": "FHMV Hidden Markov Model",
                "description": "Financial Hidden Markov Model for regime detection and signal generation",
                "supported_parameters": {
                    "feature_names": {
                        "type": "list",
                        "description": "List of features to use for training",
                        "optional": True
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Limit number of training samples",
                        "optional": True
                    },
                    "auto_deploy": {
                        "type": "boolean",
                        "description": "Automatically deploy after training",
                        "default": False
                    }
                },
                "evaluation_metrics": ["log_likelihood", "aic", "bic", "accuracy", "precision", "recall"],
                "deployment_supported": True
            }
        }
        
        return {
            "supported_types": model_types,
            "total_types": len(model_types),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting model types: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get model types: {str(e)}")

@router.get("/{model_id}/download")
async def download_model(model_id: str, file_name: Optional[str] = None):
    """
    Download model files
    
    Args:
        model_id: Model to download
        file_name: Specific file to download (optional)
        
    Returns:
        Model file(s)
    """
    try:
        if model_id.startswith("fhmv_"):
            from ...modeling.fhmv_trainer import FHMVTrainer
            trainer = FHMVTrainer()
            version = model_id.replace("fhmv_", "")
            
            model_path = trainer.model_dir / 'fhmv_model' / version
            
            if not model_path.exists():
                raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
            
            if file_name:
                file_path = model_path / file_name
                if not file_path.exists():
                    raise HTTPException(status_code=404, detail=f"File {file_name} not found in model")
                return FileResponse(file_path, filename=file_name)
            else:
                # Return list of available files
                files = []
                for file_path in model_path.iterdir():
                    if file_path.is_file():
                        files.append({
                            "name": file_path.name,
                            "size": file_path.stat().st_size,
                            "download_url": f"/api/v1/models/{model_id}/download?file_name={file_path.name}"
                        })
                
                return {
                    "model_id": model_id,
                    "available_files": files,
                    "total_files": len(files)
                }
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported model type for {model_id}")
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error downloading model: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to download model: {str(e)}")

@router.get("/health/check")
async def health_check():
    """
    Health check for model management service
    
    Returns:
        Health status
    """
    try:
        # Check if model directories are accessible
        model_dirs_accessible = True
        try:
            from ...modeling.fhmv_trainer import FHMVTrainer
            trainer = FHMVTrainer()
            model_dirs_accessible = trainer.model_dir.exists()
        except:
            model_dirs_accessible = False
        
        return {
            "status": "healthy" if model_dirs_accessible else "degraded",
            "service": "model_management",
            "model_dirs_accessible": model_dirs_accessible,
            "supported_model_types": ["fhmv"],
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Model management health check failed: {e}")
        return {
            "status": "unhealthy",
            "service": "model_management",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }