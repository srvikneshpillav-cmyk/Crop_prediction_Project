CROP_GUIDANCE = {
    "Cotton": {
        "water": "Use steady irrigation during flowering and boll formation.",
        "soil": "Keep soil well drained and avoid prolonged waterlogging.",
        "watch": "Monitor for pest pressure during warm, humid periods.",
    },
    "Groundnut": {
        "water": "Keep moisture consistent during flowering and pod development.",
        "soil": "Loose, well-drained soil supports better pod formation.",
        "watch": "Avoid excess nitrogen because groundnut fixes atmospheric nitrogen.",
    },
    "Maize": {
        "water": "Prioritize irrigation during tasseling and grain-filling stages.",
        "soil": "Balanced nitrogen and potassium improve stalk strength and yield.",
        "watch": "Watch for nutrient stress when leaves pale or growth slows.",
    },
    "Rice": {
        "water": "Maintain reliable water availability during vegetative growth.",
        "soil": "Slightly acidic to neutral soil conditions are usually suitable.",
        "watch": "Track humidity and standing-water conditions for disease risk.",
    },
    "Wheat": {
        "water": "Avoid both drought stress and excess water near grain filling.",
        "soil": "Neutral soil pH and balanced phosphorus support root growth.",
        "watch": "Cooler weather and moderate humidity are favorable.",
    },
}


def guidance_for(crop: str) -> dict[str, str]:
    return CROP_GUIDANCE.get(
        crop,
        {
            "water": "Use local agronomy guidance for irrigation planning.",
            "soil": "Validate soil fertility with a recent soil test.",
            "watch": "Monitor crop health regularly after sowing.",
        },
    )
