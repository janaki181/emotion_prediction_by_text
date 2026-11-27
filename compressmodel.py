import tensorflow as tf
import tensorflow_model_optimization as tfmot

# Load your Keras model
model = tf.keras.models.load_model('emotion_lstm_model.keras', compile=False)
    # Apply pruning (example)
pruning_params = {
    'pruning_schedule': tfmot.sparsity.keras.PolynomialDecay(
    initial_sparsity=0.50, final_sparsity=0.90,
    begin_step=0, end_step=1000, frequency=100)
}
pruned_model = tfmot.sparsity.keras.prune_low_magnitude(model, **pruning_params)
pruned_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Train the pruned model (important for performance recovery)
    # pruned_model.fit(...)

    # Export the pruned model
stripped_pruned_model = tfmot.sparsity.keras.strip_pruning(pruned_model)
stripped_pruned_model.save('pruned_emotion_lstm_model.keras')