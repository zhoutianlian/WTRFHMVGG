# After training your model
from fhmv_unified_trainer import FHMVUnifiedTrainer
from fhmv_evaluation_system import evaluate_fhmv_model

# Train model
trainer = FHMVUnifiedTrainer()
train_data = trainer.generate_synthetic_data(1000)
trainer.train_model(train_data)

# Generate test data
test_data = trainer.generate_synthetic_data(500)

# Evaluate model
evaluator = evaluate_fhmv_model(
    trainer, 
    test_data,
    true_labels=test_data['regime'].values if 'regime' in test_data else None,
    create_report=True
)

# Access specific metrics
print(f"Model Perplexity: {evaluator.metrics.perplexity:.4f}")
print(f"Entropy: {evaluator.metrics.entropy:.4f}")

# Create custom visualizations
evaluator.create_comprehensive_report('my_evaluation.html')