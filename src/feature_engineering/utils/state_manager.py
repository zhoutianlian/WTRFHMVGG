"""
Pipeline State Management and Checkpointing System
==================================================

Provides checkpoint management, state recovery, and pipeline resumption
capabilities for robust data processing.
"""

import json
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum
from dataclasses import dataclass, asdict
from contextlib import contextmanager

from .logging_utils import get_logger


class PipelineState(Enum):
    """Pipeline execution states"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    RESUMED = "resumed"


class StageState(Enum):
    """Individual stage states"""
    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class Checkpoint:
    """Checkpoint data structure"""
    stage_name: str
    timestamp: datetime
    state: StageState
    metadata: Dict[str, Any]
    records_processed: int = 0
    duration_seconds: float = 0.0
    error_message: Optional[str] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for storage"""
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        data['state'] = self.state.value
        return data
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Checkpoint':
        """Create from dictionary"""
        data = data.copy()
        data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        data['state'] = StageState(data['state'])
        return cls(**data)


class CheckpointManager:
    """Manages checkpoints in database"""
    
    def __init__(self, db_manager, logger=None):
        self.db = db_manager
        self.logger = logger or get_logger('checkpoint_manager')
        self.execution_id = str(uuid.uuid4())
        
        # Ensure checkpoint table exists
        self._create_checkpoint_table()
        
    def _create_checkpoint_table(self):
        """Create checkpoint table if not exists"""
        create_sql = """
        CREATE TABLE IF NOT EXISTS pipeline_checkpoints (
            execution_id VARCHAR(100),
            stage_name VARCHAR(100),
            timestamp TIMESTAMP,
            state VARCHAR(50),
            metadata JSONB,
            records_processed INTEGER DEFAULT 0,
            duration_seconds DECIMAL DEFAULT 0.0,
            error_message TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (execution_id, stage_name)
        )
        """
        
        with self.db.get_cursor() as cursor:
            cursor.execute(create_sql)
            
        # Create index for performance
        index_sql = """
        CREATE INDEX IF NOT EXISTS idx_checkpoints_execution 
        ON pipeline_checkpoints(execution_id, timestamp)
        """
        
        with self.db.get_cursor() as cursor:
            cursor.execute(index_sql)
            
        self.logger.debug("Checkpoint table created/verified")
        
    def save_checkpoint(self, checkpoint: Checkpoint):
        """Save checkpoint to database"""
        
        insert_sql = """
        INSERT INTO pipeline_checkpoints 
        (execution_id, stage_name, timestamp, state, metadata, 
         records_processed, duration_seconds, error_message)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (execution_id, stage_name) 
        DO UPDATE SET 
            timestamp = EXCLUDED.timestamp,
            state = EXCLUDED.state,
            metadata = EXCLUDED.metadata,
            records_processed = EXCLUDED.records_processed,
            duration_seconds = EXCLUDED.duration_seconds,
            error_message = EXCLUDED.error_message,
            created_at = CURRENT_TIMESTAMP
        """
        
        with self.db.get_cursor() as cursor:
            cursor.execute(insert_sql, (
                self.execution_id,
                checkpoint.stage_name,
                checkpoint.timestamp,
                checkpoint.state.value,
                json.dumps(checkpoint.metadata),
                checkpoint.records_processed,
                checkpoint.duration_seconds,
                checkpoint.error_message
            ))
            
        self.logger.debug(
            f"Saved checkpoint for stage {checkpoint.stage_name}",
            stage=checkpoint.stage_name,
            state=checkpoint.state.value,
            execution_id=self.execution_id
        )
        
    def get_checkpoint(self, stage_name: str) -> Optional[Checkpoint]:
        """Get latest checkpoint for a stage"""
        
        query = """
        SELECT stage_name, timestamp, state, metadata, 
               records_processed, duration_seconds, error_message
        FROM pipeline_checkpoints
        WHERE execution_id = %s AND stage_name = %s
        ORDER BY created_at DESC
        LIMIT 1
        """
        
        with self.db.get_cursor() as cursor:
            cursor.execute(query, (self.execution_id, stage_name))
            result = cursor.fetchone()
            
            if result:
                return Checkpoint(
                    stage_name=result[0],
                    timestamp=result[1],
                    state=StageState(result[2]),
                    metadata=json.loads(result[3]) if result[3] else {},
                    records_processed=result[4] or 0,
                    duration_seconds=float(result[5] or 0.0),
                    error_message=result[6]
                )
                
        return None
        
    def get_all_checkpoints(self) -> Dict[str, Checkpoint]:
        """Get all checkpoints for current execution"""
        
        query = """
        SELECT DISTINCT ON (stage_name) 
               stage_name, timestamp, state, metadata, 
               records_processed, duration_seconds, error_message
        FROM pipeline_checkpoints
        WHERE execution_id = %s
        ORDER BY stage_name, created_at DESC
        """
        
        checkpoints = {}
        
        with self.db.get_cursor() as cursor:
            cursor.execute(query, (self.execution_id,))
            
            for result in cursor.fetchall():
                checkpoint = Checkpoint(
                    stage_name=result[0],
                    timestamp=result[1],
                    state=StageState(result[2]),
                    metadata=json.loads(result[3]) if result[3] else {},
                    records_processed=result[4] or 0,
                    duration_seconds=float(result[5] or 0.0),
                    error_message=result[6]
                )
                checkpoints[checkpoint.stage_name] = checkpoint
                
        return checkpoints
        
    def get_last_successful_stage(self) -> Optional[str]:
        """Get the last successfully completed stage"""
        
        query = """
        SELECT stage_name
        FROM pipeline_checkpoints
        WHERE execution_id = %s AND state = %s
        ORDER BY timestamp DESC
        LIMIT 1
        """
        
        with self.db.get_cursor() as cursor:
            cursor.execute(query, (self.execution_id, StageState.COMPLETED.value))
            result = cursor.fetchone()
            
            return result[0] if result else None
            
    def clear_checkpoints(self):
        """Clear all checkpoints for current execution"""
        
        delete_sql = "DELETE FROM pipeline_checkpoints WHERE execution_id = %s"
        
        with self.db.get_cursor() as cursor:
            cursor.execute(delete_sql, (self.execution_id,))
            
        self.logger.info(f"Cleared all checkpoints for execution {self.execution_id}")


class PipelineStateManager:
    """Manages overall pipeline state and orchestrates checkpoint operations"""
    
    def __init__(self, db_manager, pipeline_name: str = "feature_pipeline", logger=None):
        self.db = db_manager
        self.pipeline_name = pipeline_name
        self.logger = logger or get_logger('pipeline_state')
        self.checkpoint_manager = CheckpointManager(db_manager, logger)
        
        # Define standard stages in order
        self.standard_stages = [
            'data_download',
            'data_preprocessing', 
            'feature_rpn',
            'feature_binning',
            'feature_dominance',
            'feature_signals',
            'feature_advanced',
            'visualization_generation'
        ]
        
        self.current_stage = None
        self.pipeline_state = PipelineState.PENDING
        
    @contextmanager
    def stage_context(self, stage_name: str, **metadata):
        """Context manager for executing a pipeline stage with automatic checkpointing"""
        
        import time
        
        self.current_stage = stage_name
        start_time = time.time()
        
        self.logger.info(f"🏁 Starting stage: {stage_name}")
        
        # Create initial checkpoint
        checkpoint = Checkpoint(
            stage_name=stage_name,
            timestamp=datetime.now(),
            state=StageState.IN_PROGRESS,
            metadata=metadata
        )
        self.checkpoint_manager.save_checkpoint(checkpoint)
        
        try:
            yield checkpoint
            
            # Stage completed successfully
            duration = time.time() - start_time
            checkpoint.timestamp = datetime.now()
            checkpoint.state = StageState.COMPLETED
            checkpoint.duration_seconds = duration
            
            self.checkpoint_manager.save_checkpoint(checkpoint)
            
            self.logger.info(
                f"✅ Completed stage: {stage_name}",
                duration_seconds=duration,
                records_processed=checkpoint.records_processed
            )
            
        except Exception as e:
            # Stage failed
            duration = time.time() - start_time
            checkpoint.timestamp = datetime.now()
            checkpoint.state = StageState.FAILED
            checkpoint.duration_seconds = duration
            checkpoint.error_message = str(e)
            
            self.checkpoint_manager.save_checkpoint(checkpoint)
            
            self.logger.error(
                f"❌ Failed stage: {stage_name}",
                duration_seconds=duration,
                error=str(e)
            )
            
            raise
        finally:
            self.current_stage = None
            
    def should_skip_stage(self, stage_name: str, force_refresh: bool = False) -> bool:
        """Determine if a stage should be skipped based on checkpoint status"""
        
        if force_refresh:
            return False
            
        checkpoint = self.checkpoint_manager.get_checkpoint(stage_name)
        
        if checkpoint is None:
            return False
            
        if checkpoint.state == StageState.COMPLETED:
            # Check if checkpoint is recent enough
            age_hours = (datetime.now() - checkpoint.timestamp).total_seconds() / 3600
            
            # Skip if completed within last hour (configurable)
            if age_hours < 1.0:
                self.logger.info(
                    f"⏭️ Skipping stage {stage_name} - recently completed",
                    checkpoint_age_hours=age_hours
                )
                return True
                
        return False
        
    def get_resume_point(self) -> Optional[str]:
        """Get the stage to resume from after failure"""
        
        checkpoints = self.checkpoint_manager.get_all_checkpoints()
        
        # Find first failed or incomplete stage
        for stage in self.standard_stages:
            checkpoint = checkpoints.get(stage)
            
            if checkpoint is None:
                return stage  # Stage never started
            elif checkpoint.state in [StageState.FAILED, StageState.IN_PROGRESS]:
                return stage  # Need to retry this stage
            elif checkpoint.state != StageState.COMPLETED:
                return stage  # Stage not completed
                
        # All stages completed or no stages found
        return None
        
    def get_pipeline_progress(self) -> Dict[str, Any]:
        """Get overall pipeline progress summary"""
        
        checkpoints = self.checkpoint_manager.get_all_checkpoints()
        
        progress = {
            'total_stages': len(self.standard_stages),
            'completed_stages': 0,
            'failed_stages': 0,
            'in_progress_stages': 0,
            'stages_detail': {},
            'overall_status': 'not_started',
            'completion_percentage': 0.0,
            'total_records_processed': 0,
            'total_duration_seconds': 0.0
        }
        
        for stage in self.standard_stages:
            checkpoint = checkpoints.get(stage)
            
            if checkpoint:
                progress['stages_detail'][stage] = {
                    'state': checkpoint.state.value,
                    'timestamp': checkpoint.timestamp.isoformat(),
                    'records_processed': checkpoint.records_processed,
                    'duration_seconds': checkpoint.duration_seconds,
                    'error_message': checkpoint.error_message
                }
                
                if checkpoint.state == StageState.COMPLETED:
                    progress['completed_stages'] += 1
                elif checkpoint.state == StageState.FAILED:
                    progress['failed_stages'] += 1
                elif checkpoint.state == StageState.IN_PROGRESS:
                    progress['in_progress_stages'] += 1
                    
                progress['total_records_processed'] += checkpoint.records_processed
                progress['total_duration_seconds'] += checkpoint.duration_seconds
            else:
                progress['stages_detail'][stage] = {
                    'state': 'not_started',
                    'timestamp': None,
                    'records_processed': 0,
                    'duration_seconds': 0.0,
                    'error_message': None
                }
                
        # Calculate completion percentage
        progress['completion_percentage'] = (progress['completed_stages'] / progress['total_stages']) * 100
        
        # Determine overall status
        if progress['failed_stages'] > 0:
            progress['overall_status'] = 'failed'
        elif progress['in_progress_stages'] > 0:
            progress['overall_status'] = 'in_progress'
        elif progress['completed_stages'] == progress['total_stages']:
            progress['overall_status'] = 'completed'
        else:
            progress['overall_status'] = 'partial'
            
        return progress
        
    def log_progress_summary(self):
        """Log a summary of pipeline progress"""
        
        progress = self.get_pipeline_progress()
        
        self.logger.info(
            f"📊 Pipeline Progress Summary",
            completion_percentage=progress['completion_percentage'],
            completed_stages=progress['completed_stages'],
            total_stages=progress['total_stages'],
            failed_stages=progress['failed_stages'],
            total_records=progress['total_records_processed'],
            total_duration_hours=progress['total_duration_seconds'] / 3600
        )
        
        # Log stage details
        for stage, details in progress['stages_detail'].items():
            if details['state'] != 'not_started':
                self.logger.debug(
                    f"  {stage}: {details['state']}",
                    records=details['records_processed'],
                    duration_seconds=details['duration_seconds']
                )


class StateRecovery:
    """Handles pipeline recovery and resumption logic"""
    
    def __init__(self, state_manager: PipelineStateManager, logger=None):
        self.state_manager = state_manager
        self.logger = logger or get_logger('state_recovery')
        
    def can_resume(self) -> bool:
        """Check if pipeline can be resumed"""
        resume_point = self.state_manager.get_resume_point()
        return resume_point is not None
        
    def create_recovery_plan(self) -> Dict[str, Any]:
        """Create a plan for recovering/resuming the pipeline"""
        
        progress = self.state_manager.get_pipeline_progress()
        resume_point = self.state_manager.get_resume_point()
        
        plan = {
            'can_resume': resume_point is not None,
            'resume_from_stage': resume_point,
            'stages_to_execute': [],
            'stages_to_skip': [],
            'estimated_duration_seconds': 0.0,
            'recovery_strategy': 'none'
        }
        
        if resume_point:
            # Stages to skip (already completed)
            stage_index = self.state_manager.standard_stages.index(resume_point)
            plan['stages_to_skip'] = self.state_manager.standard_stages[:stage_index]
            plan['stages_to_execute'] = self.state_manager.standard_stages[stage_index:]
            
            # Determine recovery strategy
            failed_stages = [
                stage for stage, details in progress['stages_detail'].items()
                if details['state'] == 'failed'
            ]
            
            if failed_stages:
                plan['recovery_strategy'] = 'retry_failed'
            else:
                plan['recovery_strategy'] = 'resume_incomplete'
                
            # Estimate duration based on historical data
            avg_duration = progress['total_duration_seconds'] / max(progress['completed_stages'], 1)
            plan['estimated_duration_seconds'] = avg_duration * len(plan['stages_to_execute'])
            
        return plan
        
    def execute_recovery(self, recovery_plan: Dict, pipeline_executor: callable) -> bool:
        """Execute recovery plan"""
        
        if not recovery_plan['can_resume']:
            self.logger.error("Cannot resume - no valid recovery plan")
            return False
            
        self.logger.info(
            f"🔄 Executing recovery plan",
            strategy=recovery_plan['recovery_strategy'],
            resume_from=recovery_plan['resume_from_stage'],
            stages_to_execute=len(recovery_plan['stages_to_execute'])
        )
        
        try:
            # Execute pipeline starting from resume point
            return pipeline_executor(
                start_stage=recovery_plan['resume_from_stage'],
                stages_to_execute=recovery_plan['stages_to_execute']
            )
            
        except Exception as e:
            self.logger.error(f"Recovery execution failed: {str(e)}")
            return False
            
    def cleanup_failed_state(self):
        """Clean up any inconsistent state from failed executions"""
        
        self.logger.info("🧹 Cleaning up failed state")
        
        # Reset any stages that are stuck in 'in_progress' state
        checkpoints = self.state_manager.checkpoint_manager.get_all_checkpoints()
        
        for stage_name, checkpoint in checkpoints.items():
            if checkpoint.state == StageState.IN_PROGRESS:
                # Check if it's been in progress for too long (more than 1 hour)
                age_hours = (datetime.now() - checkpoint.timestamp).total_seconds() / 3600
                
                if age_hours > 1.0:
                    self.logger.warning(
                        f"Resetting stuck stage: {stage_name}",
                        stuck_duration_hours=age_hours
                    )
                    
                    # Reset to failed state so it can be retried
                    checkpoint.state = StageState.FAILED
                    checkpoint.error_message = f"Stage stuck in progress for {age_hours:.1f} hours"
                    
                    self.state_manager.checkpoint_manager.save_checkpoint(checkpoint)