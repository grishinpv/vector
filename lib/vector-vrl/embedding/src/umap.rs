use std::{fmt, fs};

use rune_umap::{FittedUmap, Metric, Umap};

use crate::{Error, UmapConfig};

pub struct UmapProjection {
    fitted: FittedUmap,
}

impl fmt::Debug for UmapProjection {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("UmapProjection")
            .field("dimensions", &self.fitted.n_features())
            .field("training_vectors", &self.fitted.n_samples())
            .field("output_dimensions", &self.fitted.n_components())
            .finish()
    }
}

impl UmapProjection {
    /// Fits a deterministic two-dimensional projection from reference vectors.
    ///
    /// # Errors
    ///
    /// Returns an error when UMAP cannot fit the supplied points.
    pub fn fit(
        points: &[Vec<f64>],
        n_neighbors: usize,
        n_epochs: usize,
        n_transform_epochs: usize,
        random_seed: u64,
    ) -> Result<Self, Error> {
        let fitted = Umap::new()
            .n_neighbors(n_neighbors)
            .n_components(2)
            .n_epochs(n_epochs)
            .n_transform_epochs(n_transform_epochs)
            .metric(Metric::Euclidean)
            .random_seed(random_seed)
            .try_fit(points)
            .map_err(|error| projection_error(error.to_string()))?;
        Ok(Self { fitted })
    }

    /// Loads reference vectors and reconstructs their projection.
    ///
    /// # Errors
    ///
    /// Returns an error when the training file cannot be read or parsed, dimensions do not match,
    /// or UMAP cannot fit the supplied points.
    pub fn load(config: &UmapConfig, dimensions: usize) -> Result<Self, Error> {
        let contents = fs::read(&config.training_path).map_err(|error| {
            projection_error(format!(
                "failed to read training data `{}`: {error}",
                config.training_path.display()
            ))
        })?;
        let points: Vec<Vec<f64>> = serde_json::from_slice(&contents).map_err(|error| {
            projection_error(format!(
                "failed to parse training data `{}`: {error}",
                config.training_path.display()
            ))
        })?;
        if points.iter().any(|point| point.len() != dimensions) {
            return Err(projection_error(format!(
                "training vectors must have the configured embedding dimensions ({dimensions})"
            )));
        }
        Self::fit(
            &points,
            config.n_neighbors,
            config.n_epochs,
            config.n_transform_epochs,
            config.random_seed,
        )
    }

    /// Projects embedding vectors onto the fitted plane.
    ///
    /// # Errors
    ///
    /// Returns an error when an input has invalid dimensions or values, or UMAP fails to transform it.
    pub fn transform(&self, vectors: &[Vec<f32>]) -> Result<Vec<[f64; 2]>, Error> {
        if vectors.is_empty() {
            return Ok(Vec::new());
        }
        let dimensions = self.fitted.n_features();
        let inputs = vectors
            .iter()
            .map(|vector| {
                if vector.len() != dimensions {
                    return Err(projection_error(format!(
                        "input has {} dimensions; expected {dimensions}",
                        vector.len()
                    )));
                }
                if let Some(dimension) = vector.iter().position(|value| !value.is_finite()) {
                    return Err(projection_error(format!(
                        "input contains a non-finite value at dimension {dimension}"
                    )));
                }
                Ok(vector.iter().map(|value| f64::from(*value)).collect())
            })
            .collect::<Result<Vec<Vec<f64>>, _>>()?;
        let coordinates = self
            .fitted
            .try_transform(&inputs)
            .map_err(|error| projection_error(error.to_string()))?;
        if coordinates.len() != vectors.len() {
            return Err(projection_error(format!(
                "UMAP returned {} points for {} inputs",
                coordinates.len(),
                vectors.len()
            )));
        }
        coordinates
            .into_iter()
            .map(|point| {
                if point.len() != 2 || point.iter().any(|value| !value.is_finite()) {
                    return Err(projection_error(
                        "UMAP returned invalid two-dimensional coordinates",
                    ));
                }
                Ok([point[0], point[1]])
            })
            .collect()
    }
}

fn projection_error(message: impl Into<String>) -> Error {
    Error::Projection {
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn training_data() -> Vec<Vec<f64>> {
        (0..20)
            .flat_map(|index| {
                let offset = index as f64 * 0.01;
                [
                    vec![offset, offset, 0.01],
                    vec![10.0 + offset, 10.0, 10.0 - offset],
                ]
            })
            .collect()
    }

    #[test]
    fn transforms_and_reloads_finite_coordinates() {
        let training = training_data();
        let projection = UmapProjection::fit(&training, 5, 20, 10, 42).unwrap();
        let input = vec![vec![0.005, 0.005, 0.01], vec![10.005, 10.0, 9.995]];
        let expected = projection.transform(&input).unwrap();
        assert_eq!(expected.len(), 2);
        assert!(expected.iter().flatten().all(|value| value.is_finite()));

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory =
            std::env::temp_dir().join(format!("vector-umap-{}-{unique}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let training_path = directory.join("training.json");
        fs::write(&training_path, serde_json::to_vec(&training).unwrap()).unwrap();
        let config = UmapConfig {
            training_path,
            n_neighbors: 5,
            n_epochs: 20,
            n_transform_epochs: 10,
            random_seed: 42,
        };
        let loaded = UmapProjection::load(&config, 3).unwrap();
        let actual = loaded.transform(&input).unwrap();
        assert_eq!(actual, expected);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn rejects_invalid_input_dimensions() {
        let projection = UmapProjection::fit(&training_data(), 5, 5, 5, 42).unwrap();
        assert!(projection.transform(&[vec![1.0, 2.0]]).is_err());
        assert!(projection.transform(&[vec![f32::NAN, 2.0, 3.0]]).is_err());
    }
}
