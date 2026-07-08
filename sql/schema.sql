CREATE TABLE flight_missions (
    mission_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    mission_date DATE NOT NULL,

    region VARCHAR(50) NOT NULL,

    video_count INTEGER NOT NULL
        CHECK (video_count > 0),

    total_video_duration_minutes NUMERIC(8, 2) NOT NULL
        CHECK (total_video_duration_minutes > 0)
);


CREATE TABLE pipeline_runs (
    run_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    mission_id BIGINT NOT NULL
        REFERENCES flight_missions (mission_id),

    started_at TIMESTAMP WITH TIME ZONE NOT NULL,

    finished_at TIMESTAMP WITH TIME ZONE NOT NULL,

    extracted_images INTEGER NOT NULL
        CHECK (extracted_images >= 0),

    duplicate_images_removed INTEGER NOT NULL
        CHECK (duplicate_images_removed >= 0),

    invalid_images_removed INTEGER NOT NULL
        CHECK (invalid_images_removed >= 0),

    output_images INTEGER NOT NULL
        CHECK (output_images >= 0),

    status VARCHAR(20) NOT NULL
        CHECK (status IN ('success', 'failed')),

    failure_stage VARCHAR(40),

    error_message TEXT,

    CHECK (finished_at >= started_at),

    CHECK (
        (
            status = 'success'
            AND duplicate_images_removed
                + invalid_images_removed
                + output_images
                = extracted_images
        )
        OR
        (
            status = 'failed'
            AND duplicate_images_removed
                + invalid_images_removed
                + output_images
                <= extracted_images
        )
    ),

    CHECK (
        (
            status = 'success'
            AND failure_stage IS NULL
            AND error_message IS NULL
        )
        OR
        (
            status = 'failed'
            AND failure_stage IS NOT NULL
            AND error_message IS NOT NULL
        )
    )
);


CREATE TABLE model_metrics (
    model_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    model_name VARCHAR(80) NOT NULL,

    model_version VARCHAR(30) NOT NULL,

    training_date DATE NOT NULL,

    precision NUMERIC(5, 4) NOT NULL
        CHECK (precision BETWEEN 0 AND 1),

    recall NUMERIC(5, 4) NOT NULL
        CHECK (recall BETWEEN 0 AND 1),

    map50 NUMERIC(5, 4) NOT NULL
        CHECK (map50 BETWEEN 0 AND 1),

    map50_95 NUMERIC(5, 4) NOT NULL
        CHECK (map50_95 BETWEEN 0 AND 1),

    UNIQUE (model_name, model_version)
);


CREATE TABLE detections (
    detection_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    run_id BIGINT NOT NULL
        REFERENCES pipeline_runs (run_id),

    model_id BIGINT NOT NULL
        REFERENCES model_metrics (model_id),

    image_name VARCHAR(255) NOT NULL,

    class_name VARCHAR(80) NOT NULL,

    confidence NUMERIC(5, 4) NOT NULL
        CHECK (confidence BETWEEN 0 AND 1)
);