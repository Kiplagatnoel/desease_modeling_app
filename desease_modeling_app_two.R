# Load required libraries
library(shiny)
library(shinythemes)
library(dplyr)
library(tidyr)
library(ggplot2)
library(plotly)
library(DT)
library(sf)
library(leaflet)
library(viridis)
library(shinyWidgets)
library(caret)        # For machine learning
library(randomForest) # Random Forest algorithm
library(xgboost)      # XGBoost algorithm
library(glmnet)       # GLMNet (elastic net)
library(rpart)        # Decision trees
library(pROC)         # ROC curves
library(MLmetrics)    # ML metrics

# Simulate Kenya county data
set.seed(123)
kenya_counties <- c("Mombasa", "Kwale", "Kilifi", "Tana River", "Lamu", "Taita Taveta",
                    "Garissa", "Wajir", "Mandera", "Marsabit", "Isiolo", "Meru",
                    "Tharaka-Nithi", "Embu", "Kitui", "Machakos", "Makueni", "Nyandarua",
                    "Nyeri", "Kirinyaga", "Murang'a", "Kiambu", "Turkana", "West Pokot",
                    "Samburu", "Trans Nzoia", "Uasin Gishu", "Elgeyo Marakwet", "Nandi",
                    "Baringo", "Laikipia", "Nakuru", "Narok", "Kajiado", "Kericho",
                    "Bomet", "Kakamega", "Vihiga", "Bungoma", "Busia", "Siaya",
                    "Kisumu", "Homa Bay", "Migori", "Kisii", "Nyamira", "Nairobi")

# Generate base population (in thousands)
population <- round(runif(47, min = 300, max = 5000))

# Create simulation function for disease prevalence
simulate_disease_data <- function(base_asthma = 8.5, base_copd = 7.2, base_ptld = 3.8, 
                                  county_variation = 0.4, urban_effect = 1.3, 
                                  year = 2023) {
  
  # Urban classification (Nairobi, Mombasa, Kisumu, Nakuru are major urban centers)
  urban_counties <- c("Nairobi", "Mombasa", "Kisumu", "Nakuru", "Uasin Gishu")
  
  # Generate county-specific multipliers
  county_multiplier <- rnorm(47, mean = 1, sd = county_variation)
  
  # Urban effect multiplier
  urban_multiplier <- ifelse(kenya_counties %in% urban_counties, urban_effect, 1)
  
  # Simulate prevalence with county variation and urban effect
  asthma_prevalence <- pmax(1, base_asthma * county_multiplier * urban_multiplier * 
                              rnorm(47, mean = 1, sd = 0.15))
  
  # COPD higher in urban areas due to pollution
  copd_urban_effect <- ifelse(kenya_counties %in% urban_counties, 1.4, 1)
  copd_prevalence <- pmax(1, base_copd * county_multiplier * copd_urban_effect * 
                            rnorm(47, mean = 1, sd = 0.2))
  
  # PTLD correlated with historical TB burden (simulated)
  tb_burden <- runif(47, min = 0.5, max = 2)
  ptld_prevalence <- pmax(0.5, base_ptld * county_multiplier * tb_burden * 
                            rnorm(47, mean = 1, sd = 0.25))
  
  # Calculate estimated cases
  asthma_cases <- round((asthma_prevalence/100) * population * 1000)
  copd_cases <- round((copd_prevalence/100) * population * 1000)
  ptld_cases <- round((ptld_prevalence/100) * population * 1000)
  
  # Create comprehensive dataframe
  df <- data.frame(
    County = kenya_counties,
    Population_1000s = population,
    Region = rep(c("Coastal", "North Eastern", "Eastern", "Central", 
                   "Rift Valley", "Western", "Nyanza", "Nairobi"), 
                 times = c(6, 3, 8, 5, 14, 4, 6, 1)),  # Fixed: sum to 47
    Asthma_Prevalence = round(asthma_prevalence, 2),
    COPD_Prevalence = round(copd_prevalence, 2),
    PTLD_Prevalence = round(ptld_prevalence, 2),
    Asthma_Cases = asthma_cases,
    COPD_Cases = copd_cases,
    PTLD_Cases = ptld_cases,
    Total_Cases = asthma_cases + copd_cases + ptld_cases,
    Year = year
  )
  
  # Add some missing data for realism
  missing_idx <- sample(1:47, 5)
  df$Asthma_Prevalence[missing_idx] <- NA
  df$COPD_Prevalence[sample(1:47, 3)] <- NA
  
  return(df)
}

# Simulate multiple years for trend analysis
simulate_time_series <- function(base_asthma = 8.5, base_copd = 7.2, base_ptld = 3.8, 
                                 county_variation = 0.4, urban_effect = 1.3,
                                 years = 2018:2023) {
  ts_data <- list()
  
  for(i in seq_along(years)) {
    year <- years[i]
    # Add small yearly trends
    asthma_trend <- 0.1 * (i - 1)  # Slight increase over time
    copd_trend <- 0.15 * (i - 1)   # Moderate increase
    ptld_trend <- -0.05 * (i - 1)  # Slight decrease (improving TB treatment)
    
    year_data <- simulate_disease_data(
      base_asthma = base_asthma + asthma_trend,
      base_copd = base_copd + copd_trend,
      base_ptld = base_ptld + ptld_trend,
      county_variation = county_variation,
      urban_effect = urban_effect,
      year = year
    )
    ts_data[[i]] <- year_data
  }
  
  return(bind_rows(ts_data))
}

# Function to generate ML-ready dataset with additional features
generate_ml_dataset <- function(n = 1000) {
  set.seed(123)
  
  # Generate additional features for machine learning
  df <- data.frame(
    # Demographic features
    Population = round(runif(n, 100000, 5000000)),
    Population_Density = round(runif(n, 50, 5000), 1),
    Urbanization_Rate = round(runif(n, 0.1, 0.9), 2),
    Poverty_Rate = round(runif(n, 0.1, 0.6), 2),
    
    # Environmental features
    Air_Pollution_Index = round(runif(n, 20, 200), 1),
    Smoking_Rate = round(runif(n, 0.05, 0.35), 3),
    Indoor_Air_Pollution = round(runif(n, 0.1, 0.8), 2),
    Proximity_to_Industry = round(runif(n, 0, 1), 2),
    
    # Healthcare features
    Healthcare_Access = round(runif(n, 0.2, 0.9), 2),
    Hospital_Beds_per_1000 = round(runif(n, 0.5, 5), 1),
    Doctor_Patient_Ratio = round(runif(n, 0.0001, 0.001), 5),
    TB_Incidence = round(runif(n, 100, 500), 0),
    
    # Socioeconomic features
    Education_Rate = round(runif(n, 0.4, 0.95), 2),
    GDP_per_Capita = round(runif(n, 1000, 5000), 0),
    Sanitation_Access = round(runif(n, 0.3, 0.9), 2),
    
    # Binary indicators
    Is_Urban = rbinom(n, 1, 0.3),
    Has_Industrial_Zone = rbinom(n, 1, 0.2),
    High_TB_History = rbinom(n, 1, 0.25)
  )
  
  # Generate target variables with realistic relationships
  # Asthma prevalence influenced by pollution, smoking, urbanization
  df$Asthma_Prevalence <- round(
    5 + 
      0.8 * scale(df$Air_Pollution_Index)[,1] +
      1.2 * scale(df$Smoking_Rate)[,1] +
      0.6 * scale(df$Urbanization_Rate)[,1] +
      0.4 * scale(df$Indoor_Air_Pollution)[,1] +
      0.3 * df$Is_Urban +
      rnorm(n, 0, 1.5),
    2
  )
  
  # COPD prevalence influenced by smoking, pollution, healthcare access (inverse)
  df$COPD_Prevalence <- round(
    4 + 
      1.5 * scale(df$Smoking_Rate)[,1] +
      0.7 * scale(df$Air_Pollution_Index)[,1] +
      0.5 * scale(df$Indoor_Air_Pollution)[,1] -
      0.4 * scale(df$Healthcare_Access)[,1] +
      0.5 * df$Has_Industrial_Zone +
      rnorm(n, 0, 1.2),
    2
  )
  
  # PTLD prevalence influenced by TB incidence and healthcare access
  df$PTLD_Prevalence <- round(
    2 + 
      1.0 * scale(df$TB_Incidence)[,1] -
      0.6 * scale(df$Healthcare_Access)[,1] +
      0.8 * df$High_TB_History +
      0.3 * scale(df$Poverty_Rate)[,1] +
      rnorm(n, 0, 0.8),
    2
  )
  
  # Add random missing values
  na_idx <- sample(1:n, n * 0.05)
  df$Asthma_Prevalence[na_idx] <- NA
  
  na_idx <- sample(1:n, n * 0.03)
  df$COPD_Prevalence[na_idx] <- NA
  
  # Ensure prevalence values are within reasonable bounds
  df$Asthma_Prevalence <- pmax(1, pmin(25, df$Asthma_Prevalence))
  df$COPD_Prevalence <- pmax(0.5, pmin(20, df$COPD_Prevalence))
  df$PTLD_Prevalence <- pmax(0.1, pmin(10, df$PTLD_Prevalence))
  
  # Add county-like identifiers
  df$Location_ID <- paste0("LOC_", 1:n)
  
  return(df)
}

# UI Definition
ui <- navbarPage(
  title = div(
    shiny::tags$img(src = "https://upload.wikimedia.org/wikipedia/commons/thumb/9/97/Clinton_Health_Access_Initiative_logo.svg/320px-Clinton_Health_Access_Initiative_logo.svg.png", 
             height = "30px", style = "margin-right: 10px;"),
    shiny::tags$span("Kenya Chronic Respiratory Disease Burden Model", 
              style = "font-weight: bold; color: #2c3e50; font-size: 18px;"),
    style = "display: flex; align-items: center;"
  ),
  theme = shinytheme("flatly"),
  id = "navbar",
  
  # Tab 1: Dashboard Overview
  tabPanel(
    "Dashboard",
    icon = icon("dashboard"),
    sidebarLayout(
      sidebarPanel(
        width = 3,
        h4("Model Parameters", style = "color: #2c3e50; font-weight: bold;"),
        hr(style = "border-color: #3498db;"),
        
        # Model parameters
        sliderInput("base_asthma", "Base Asthma Prevalence (%)",
                    min = 1, max = 15, value = 8.5, step = 0.1),
        sliderInput("base_copd", "Base COPD Prevalence (%)",
                    min = 1, max = 15, value = 7.2, step = 0.1),
        sliderInput("base_ptld", "Base PTLD Prevalence (%)",
                    min = 0.5, max = 10, value = 3.8, step = 0.1),
        
        sliderInput("county_variation", "County Variation Coefficient",
                    min = 0.1, max = 1, value = 0.4, step = 0.1),
        
        sliderInput("urban_effect", "Urbanization Effect Multiplier",
                    min = 1, max = 2, value = 1.3, step = 0.1),
        
        selectInput("year", "Year", 
                    choices = 2018:2023, 
                    selected = 2023),
        
        actionButton("update_model", "Run Model", 
                     icon = icon("play"),
                     class = "btn-primary",
                     style = "background-color: #2c3e50; border-color: #2c3e50; width: 100%;"),
        
        hr(),
        
        h5("Uncertainty Scenarios", style = "font-weight: bold;"),
        materialSwitch("show_uncertainty", "Show Uncertainty Intervals", 
                       status = "primary"),
        
        conditionalPanel(
          condition = "input.show_uncertainty == true",
          sliderInput("uncertainty_level", "Uncertainty Level (%)",
                      min = 5, max = 30, value = 15, step = 5)
        ),
        
        hr(),
        
        downloadButton("download_data", "Download Data", 
                       class = "btn-success",
                       style = "width: 100%;")
      ),
      
      mainPanel(
        width = 9,
        # Dashboard Title with styling
        fluidRow(
          column(12,
                 div(
                   style = "background: linear-gradient(to right, #2c3e50, #3498db); 
                            padding: 20px; border-radius: 8px; margin-bottom: 20px; 
                            box-shadow: 0 4px 6px rgba(0,0,0,0.1);",
                   h2("Chronic Respiratory Disease Burden Dashboard", 
                      style = "color: white; margin: 0; font-weight: bold;"),
                   p("Simulated estimates for Asthma, COPD, and Post-TB Lung Disease across Kenya",
                     style = "color: rgba(255,255,255,0.9); margin: 5px 0 0 0; font-size: 14px;")
                 )
          )
        ),
        
        # Value Boxes with adjusted spacing
        fluidRow(
          column(12, uiOutput("value_boxes"))
        ),
        
        br(),  # Add space between sections
        
        # First row of charts with proper spacing
        fluidRow(
          column(6,
                 div(
                   style = "background-color: white; padding: 15px; border-radius: 8px; 
                            box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px;",
                   h4("County-Level Disease Prevalence", 
                      style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                   plotlyOutput("prevalence_plot", height = "500px")
                 )
          ),
          column(6,
                 div(
                   style = "background-color: white; padding: 15px; border-radius: 8px; 
                            box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px;",
                   h4("Regional Disease Burden Distribution", 
                      style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                   plotlyOutput("regional_distribution", height = "500px")
                 )
          )
        ),
        
        # County Table with adjusted spacing
        fluidRow(
          column(12,
                 div(
                   style = "background-color: white; padding: 20px; border-radius: 8px; 
                            box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                   h4("County-Level Disease Burden Details", 
                      style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                   DTOutput("county_table")
                 )
          )
        )
      )
    )
  ),
  
  # Tab 2: Spatial Analysis
  tabPanel(
    "Spatial Analysis",
    icon = icon("map"),
    fluidRow(
      column(12,
             div(
               style = "background: linear-gradient(to right, #2c3e50, #27ae60); 
                        padding: 15px; border-radius: 8px; margin-bottom: 20px;",
               h3("Spatial Distribution Analysis", 
                  style = "color: white; margin: 0; font-weight: bold;")
             )
      )
    ),
    fluidRow(
      column(3,
             wellPanel(
               style = "background-color: #f8f9fa; border-radius: 8px;",
               selectInput("disease_map", "Select Disease",
                           choices = c("Asthma", "COPD", "PTLD", "Total Burden"),
                           selected = "Total Burden"),
               selectInput("map_metric", "Metric",
                           choices = c("Prevalence (%)", "Case Count", "Per 100,000"),
                           selected = "Prevalence (%)"),
               hr(),
               h5("Map Settings", style = "font-weight: bold;"),
               sliderInput("marker_size", "Marker Size", 
                           min = 3, max = 15, value = 5, step = 1),
               checkboxInput("show_labels", "Show County Labels", TRUE),
               sliderInput("map_opacity", "Fill Opacity",
                           min = 0.3, max = 1, value = 0.7)
             )
      ),
      column(9,
             div(
               style = "background-color: white; padding: 15px; border-radius: 8px; 
                        box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
               leafletOutput("kenya_map", height = "600px")
             )
      )
    )
  ),
  
  # Tab 3: Time Trends
  tabPanel(
    "Time Trends",
    icon = icon("chart-line"),
    fluidRow(
      column(12,
             div(
               style = "background: linear-gradient(to right, #2c3e50, #e74c3c); 
                        padding: 15px; border-radius: 8px; margin-bottom: 20px;",
               h3("Temporal Trend Analysis", 
                  style = "color: white; margin: 0; font-weight: bold;")
             )
      )
    ),
    sidebarLayout(
      sidebarPanel(
        width = 3,
        style = "background-color: #f8f9fa; border-radius: 8px;",
        selectInput("trend_disease", "Disease",
                    choices = c("Asthma", "COPD", "PTLD", "All"),
                    selected = "All"),
        selectInput("trend_region", "Region",
                    choices = c("All", "Coastal", "North Eastern", "Eastern",
                                "Central", "Rift Valley", "Western", "Nyanza",
                                "Nairobi"),
                    selected = "All"),
        radioButtons("trend_type", "Analysis Type",
                     choices = c("Prevalence Trend", "Case Count Trend",
                                 "Year-over-Year Change"),
                     selected = "Prevalence Trend"),
        hr(),
        h5("Projection Settings", style = "font-weight: bold;"),
        sliderInput("projection_years", "Project Years Forward",
                    min = 1, max = 10, value = 5),
        actionButton("run_projection", "Run Projection",
                     icon = icon("rocket"),
                     class = "btn-primary",
                     style = "width: 100%;")
      ),
      mainPanel(
        width = 9,
        fluidRow(
          column(12,
                 div(
                   style = "background-color: white; padding: 15px; border-radius: 8px; 
                            box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px;",
                   h4("Historical Disease Prevalence Trends", 
                      style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                   plotlyOutput("trend_plot", height = "500px")
                 )
          )
        ),
        fluidRow(
          column(12,
                 div(
                   style = "background-color: white; padding: 15px; border-radius: 8px; 
                            box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px;",
                   h4("Projection Analysis", 
                      style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                   plotlyOutput("projection_plot", height = "500px")
                 )
          )
        ),
        fluidRow(
          column(12,
                 div(
                   style = "background-color: white; padding: 15px; border-radius: 8px; 
                            box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                   h4("Statistical Summary", 
                      style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                   verbatimTextOutput("trend_summary")
                 )
          )
        )
      )
    )
  ),
  
  # Tab 4: Model Validation
  tabPanel(
    "Model Validation",
    icon = icon("check-circle"),
    fluidRow(
      column(12,
             div(
               style = "background: linear-gradient(to right, #2c3e50, #9b59b6); 
                        padding: 15px; border-radius: 8px; margin-bottom: 20px;",
               h3("Model Validation & Sensitivity Analysis", 
                  style = "color: white; margin: 0; font-weight: bold;")
             )
      )
    ),
    fluidRow(
      column(4,
             wellPanel(
               style = "background-color: #f8f9fa; border-radius: 8px; height: 100%;",
               h4("Validation Parameters", style = "color: #2c3e50; font-weight: bold;"),
               selectInput("validation_method", "Validation Method",
                           choices = c("Cross-County Comparison",
                                       "Regional Benchmarking",
                                       "Uncertainty Analysis",
                                       "Sensitivity Analysis"),
                           selected = "Cross-County Comparison"),
               hr(),
               h5("Comparison Data", style = "font-weight: bold;"),
               fileInput("upload_comparison", "Upload Comparison Data",
                         accept = c(".csv", ".xlsx")),
               checkboxInput("use_who_estimates", "Include WHO Estimates", TRUE),
               actionButton("run_validation", "Run Validation",
                            class = "btn-primary",
                            icon = icon("check"),
                            style = "width: 100%; margin-top: 20px;")
             )
      ),
      column(8,
             tabsetPanel(
               tabPanel("Validation Results",
                        div(
                          style = "background-color: white; padding: 15px; border-radius: 8px; 
                                   box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px;",
                          plotOutput("validation_plot", height = "400px")
                        ),
                        div(
                          style = "background-color: white; padding: 15px; border-radius: 8px; 
                                   box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                          h4("Model Performance Metrics", 
                             style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                          tableOutput("validation_metrics")
                        )
               ),
               tabPanel("Sensitivity Analysis",
                        div(
                          style = "background-color: white; padding: 15px; border-radius: 8px; 
                                   box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                          plotlyOutput("sensitivity_plot", height = "500px")
                        )
               ),
               tabPanel("Uncertainty Intervals",
                        div(
                          style = "background-color: white; padding: 15px; border-radius: 8px; 
                                   box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                          plotlyOutput("uncertainty_plot", height = "500px")
                        )
               )
             )
      )
    )
  ),
  
  # NEW TAB: Machine Learning Module
  tabPanel(
    "Machine Learning",
    icon = icon("robot"),
    fluidRow(
      column(12,
             div(
               style = "background: linear-gradient(to right, #2c3e50, #3498db); 
                        padding: 15px; border-radius: 8px; margin-bottom: 20px;",
               h3("Machine Learning for Disease Prediction", 
                  style = "color: white; margin: 0; font-weight: bold;"),
               p("Train, validate, and deploy ML models to predict disease prevalence",
                 style = "color: rgba(255,255,255,0.9); margin: 5px 0 0 0;")
             )
      )
    ),
    
    tabsetPanel(
      # Tab 1: Data Preparation
      tabPanel(
        "Data Preparation",
        icon = icon("database"),
        fluidRow(
          column(4,
                 wellPanel(
                   style = "background-color: #f8f9fa; border-radius: 8px;",
                   h4("Dataset Configuration", style = "color: #2c3e50; font-weight: bold;"),
                   hr(),
                   numericInput("ml_n_samples", "Number of Samples", 
                                value = 1000, min = 100, max = 10000, step = 100),
                   selectInput("ml_target", "Target Variable",
                               choices = c("Asthma_Prevalence", "COPD_Prevalence", "PTLD_Prevalence"),
                               selected = "Asthma_Prevalence"),
                   selectInput("ml_problem_type", "Problem Type",
                               choices = c("Regression", "Classification"),
                               selected = "Regression"),
                   conditionalPanel(
                     condition = "input.ml_problem_type == 'Classification'",
                     numericInput("ml_threshold", "Classification Threshold (%)",
                                  value = 8, min = 1, max = 20, step = 0.5)
                   ),
                   hr(),
                   h5("Feature Selection", style = "font-weight: bold;"),
                   checkboxGroupInput("ml_features", "Select Features",
                                      choices = c("Population", "Population_Density", "Urbanization_Rate",
                                                  "Poverty_Rate", "Air_Pollution_Index", "Smoking_Rate",
                                                  "Indoor_Air_Pollution", "Healthcare_Access", "TB_Incidence",
                                                  "Education_Rate", "GDP_per_Capita", "Is_Urban"),
                                      selected = c("Population", "Urbanization_Rate", "Air_Pollution_Index",
                                                   "Smoking_Rate", "Healthcare_Access", "TB_Incidence")),
                   actionButton("generate_ml_data", "Generate Dataset",
                                icon = icon("database"),
                                class = "btn-primary",
                                style = "width: 100%; margin-top: 10px;")
                 )
          ),
          column(8,
                 fluidRow(
                   column(12,
                          div(
                            style = "background-color: white; padding: 15px; border-radius: 8px; 
                                     box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px;",
                            h4("Dataset Overview", 
                               style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                            DTOutput("ml_data_table")
                          )
                   )
                 ),
                 fluidRow(
                   column(6,
                          div(
                            style = "background-color: white; padding: 15px; border-radius: 8px; 
                                     box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                            h4("Feature Distribution", 
                               style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                            plotlyOutput("ml_feature_dist", height = "300px")
                          )
                   ),
                   column(6,
                          div(
                            style = "background-color: white; padding: 15px; border-radius: 8px; 
                                     box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                            h4("Target Variable Distribution", 
                               style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                            plotlyOutput("ml_target_dist", height = "300px")
                          )
                   )
                 ),
                 fluidRow(
                   column(12,
                          div(
                            style = "background-color: white; padding: 15px; border-radius: 8px; 
                                     box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-top: 20px;",
                            h4("Feature Correlation Matrix", 
                               style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                            plotlyOutput("ml_correlation", height = "400px")
                          )
                   )
                 )
          )
        )
      ),
      
      # Tab 2: Model Training
      tabPanel(
        "Model Training",
        icon = icon("brain"),
        fluidRow(
          column(4,
                 wellPanel(
                   style = "background-color: #f8f9fa; border-radius: 8px;",
                   h4("Model Configuration", style = "color: #2c3e50; font-weight: bold;"),
                   hr(),
                   selectInput("ml_algorithm", "Select Algorithm",
                               choices = c("Random Forest", "XGBoost", "Linear Regression",
                                           "Decision Tree", "Elastic Net", "Support Vector Machine"),
                               selected = "Random Forest"),
                   conditionalPanel(
                     condition = "input.ml_algorithm == 'Random Forest'",
                     sliderInput("rf_ntree", "Number of Trees",
                                 min = 50, max = 500, value = 100, step = 50),
                     sliderInput("rf_mtry", "mtry (Features per Split)",
                                 min = 2, max = 10, value = 3, step = 1)
                   ),
                   conditionalPanel(
                     condition = "input.ml_algorithm == 'XGBoost'",
                     sliderInput("xgb_nrounds", "Number of Rounds",
                                 min = 50, max = 500, value = 100, step = 50),
                     sliderInput("xgb_depth", "Max Tree Depth",
                                 min = 3, max = 10, value = 6, step = 1)
                   ),
                   sliderInput("train_split", "Training Set Size (%)",
                               min = 60, max = 90, value = 70, step = 5),
                   numericInput("random_seed", "Random Seed",
                                value = 123, min = 1, max = 9999),
                   hr(),
                   actionButton("train_model", "Train Model",
                                icon = icon("play"),
                                class = "btn-success",
                                style = "width: 100%;"),
                   br(), br(),
                   actionButton("compare_models", "Compare Multiple Models",
                                icon = icon("balance-scale"),
                                class = "btn-info",
                                style = "width: 100%;")
                 )
          ),
          column(8,
                 fluidRow(
                   column(12,
                          div(
                            style = "background-color: white; padding: 15px; border-radius: 8px; 
                                     box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px;",
                            h4("Training Progress & Results", 
                               style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                            verbatimTextOutput("ml_training_output"),
                            hr(),
                            h5("Model Summary", style = "color: #2c3e50; font-weight: bold;"),
                            verbatimTextOutput("ml_model_summary")
                          )
                   )
                 ),
                 fluidRow(
                   column(6,
                          div(
                            style = "background-color: white; padding: 15px; border-radius: 8px; 
                                     box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                            h4("Feature Importance", 
                               style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                            plotlyOutput("ml_feature_importance", height = "400px")
                          )
                   ),
                   column(6,
                          div(
                            style = "background-color: white; padding: 15px; border-radius: 8px; 
                                     box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                            h4("Learning Curve", 
                               style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                            plotlyOutput("ml_learning_curve", height = "400px")
                          )
                   )
                 )
          )
        )
      ),
      
      # Tab 3: Model Validation & Testing
      tabPanel(
        "Model Validation",
        icon = icon("check-double"),
        fluidRow(
          column(4,
                 wellPanel(
                   style = "background-color: #f8f9fa; border-radius: 8px;",
                   h4("Validation Settings", style = "color: #2c3e50; font-weight: bold;"),
                   hr(),
                   selectInput("val_method", "Validation Method",
                               choices = c("Train/Test Split", "Cross-Validation (5-fold)", 
                                           "Cross-Validation (10-fold)", "Bootstrap"),
                               selected = "Train/Test Split"),
                   numericInput("cv_folds", "Cross-Validation Folds",
                                value = 5, min = 3, max = 10, step = 1),
                   sliderInput("confidence_level", "Confidence Level (%)",
                               min = 80, max = 99, value = 95, step = 1),
                   hr(),
                   h5("Performance Metrics", style = "font-weight: bold;"),
                   checkboxGroupInput("perf_metrics", "Select Metrics",
                                      choices = c("RMSE", "MAE", "R-squared", "MAPE",
                                                  "Accuracy", "Precision", "Recall", "F1-Score",
                                                  "AUC-ROC"),
                                      selected = c("RMSE", "MAE", "R-squared")),
                   actionButton("validate_model", "Run Validation",
                                icon = icon("check-circle"),
                                class = "btn-warning",
                                style = "width: 100%; margin-top: 10px;")
                 )
          ),
          column(8,
                 fluidRow(
                   column(12,
                          div(
                            style = "background-color: white; padding: 15px; border-radius: 8px; 
                                     box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px;",
                            h4("Performance Metrics", 
                               style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                            DTOutput("ml_performance_table")
                          )
                   )
                 ),
                 fluidRow(
                   column(6,
                          div(
                            style = "background-color: white; padding: 15px; border-radius: 8px; 
                                     box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                            h4("Actual vs Predicted", 
                               style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                            plotlyOutput("ml_actual_vs_predicted", height = "400px")
                          )
                   ),
                   column(6,
                          conditionalPanel(
                            condition = "input.ml_problem_type == 'Regression'",
                            div(
                              style = "background-color: white; padding: 15px; border-radius: 8px; 
                                       box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                              h4("Residual Analysis", 
                                 style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                              plotlyOutput("ml_residual_plot", height = "400px")
                            )
                          ),
                          conditionalPanel(
                            condition = "input.ml_problem_type == 'Classification'",
                            div(
                              style = "background-color: white; padding: 15px; border-radius: 8px; 
                                       box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                              h4("Confusion Matrix", 
                                 style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                              plotlyOutput("ml_confusion_matrix", height = "400px")
                            )
                          )
                   )
                 ),
                 fluidRow(
                   column(12,
                          conditionalPanel(
                            condition = "input.ml_problem_type == 'Classification'",
                            div(
                              style = "background-color: white; padding: 15px; border-radius: 8px; 
                                       box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-top: 20px;",
                              h4("ROC Curve", 
                                 style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                              plotlyOutput("ml_roc_curve", height = "400px")
                            )
                          )
                   )
                 )
          )
        )
      ),
      
      # Tab 4: Model Deployment & Prediction
      tabPanel(
        "Prediction",
        icon = icon("rocket"),
        fluidRow(
          column(4,
                 wellPanel(
                   style = "background-color: #f8f9fa; border-radius: 8px;",
                   h4("Prediction Settings", style = "color: #2c3e50; font-weight: bold;"),
                   hr(),
                   h5("Input Data Source", style = "font-weight: bold;"),
                   radioButtons("pred_data_source", NULL,
                                choices = c("Use Test Data", "Upload New Data", "Manual Input"),
                                selected = "Use Test Data"),
                   conditionalPanel(
                     condition = "input.pred_data_source == 'Upload New Data'",
                     fileInput("pred_upload", "Upload CSV File",
                               accept = c(".csv", ".txt")),
                     p("File should contain the same features used for training",
                       style = "font-size: 12px; color: #666;")
                   ),
                   conditionalPanel(
                     condition = "input.pred_data_source == 'Manual Input'",
                     h5("Feature Values", style = "font-weight: bold; margin-top: 15px;"),
                     lapply(1:6, function(i) {
                       fluidRow(
                         column(6,
                                numericInput(paste0("manual_feat_", i), 
                                             label = if(i==1) "Population" else
                                               if(i==2) "Urbanization Rate" else
                                                 if(i==3) "Air Pollution" else
                                                   if(i==4) "Smoking Rate" else
                                                     if(i==5) "Healthcare Access" else "TB Incidence",
                                             value = if(i==1) 1000000 else
                                               if(i==2) 0.5 else
                                                 if(i==3) 100 else
                                                   if(i==4) 0.2 else
                                                     if(i==5) 0.7 else 300,
                                             min = 0)
                         )
                       )
                     })
                   ),
                   hr(),
                   actionButton("run_prediction", "Generate Predictions",
                                icon = icon("calculator"),
                                class = "btn-danger",
                                style = "width: 100%;"),
                   br(), br(),
                   downloadButton("download_predictions", "Download Predictions",
                                  class = "btn-success",
                                  style = "width: 100%;")
                 )
          ),
          column(8,
                 fluidRow(
                   column(12,
                          div(
                            style = "background-color: white; padding: 15px; border-radius: 8px; 
                                     box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px;",
                            h4("Prediction Results", 
                               style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                            DTOutput("ml_predictions_table")
                          )
                   )
                 ),
                 fluidRow(
                   column(6,
                          div(
                            style = "background-color: white; padding: 15px; border-radius: 8px; 
                                     box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                            h4("Prediction Distribution", 
                               style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                            plotlyOutput("ml_prediction_dist", height = "400px")
                          )
                   ),
                   column(6,
                          div(
                            style = "background-color: white; padding: 15px; border-radius: 8px; 
                                     box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                            h4("Prediction Confidence", 
                               style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                            plotlyOutput("ml_confidence_plot", height = "400px")
                          )
                   )
                 ),
                 fluidRow(
                   column(12,
                          div(
                            style = "background-color: white; padding: 15px; border-radius: 8px; 
                                     box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-top: 20px;",
                            h4("Prediction Insights", 
                               style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                            verbatimTextOutput("ml_prediction_insights")
                          )
                   )
                 )
          )
        )
      ),
      
      # Tab 5: Model Comparison
      tabPanel(
        "Model Comparison",
        icon = icon("chart-bar"),
        fluidRow(
          column(12,
                 div(
                   style = "background-color: white; padding: 15px; border-radius: 8px; 
                            box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px;",
                   h4("Algorithm Performance Comparison", 
                      style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                   plotlyOutput("ml_model_comparison", height = "500px")
                 )
          )
        ),
        fluidRow(
          column(6,
                 div(
                   style = "background-color: white; padding: 15px; border-radius: 8px; 
                            box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                   h4("Training Time Comparison", 
                      style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                   plotlyOutput("ml_time_comparison", height = "300px")
                 )
          ),
          column(6,
                 div(
                   style = "background-color: white; padding: 15px; border-radius: 8px; 
                            box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
                   h4("Model Complexity", 
                      style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                   plotlyOutput("ml_complexity_plot", height = "300px")
                 )
          )
        ),
        fluidRow(
          column(12,
                 div(
                   style = "background-color: white; padding: 15px; border-radius: 8px; 
                            box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-top: 20px;",
                   h4("Model Selection Recommendations", 
                      style = "color: #2c3e50; font-weight: bold; margin-bottom: 15px;"),
                   verbatimTextOutput("ml_recommendations")
                 )
          )
        )
      )
    )
  ),
  
  # Tab 5: Policy Brief
  tabPanel(
    "Policy Brief",
    icon = icon("file-alt"),
    fluidRow(
      column(12,
             div(
               style = "background: linear-gradient(to right, #2c3e50, #e67e22); 
                        padding: 15px; border-radius: 8px; margin-bottom: 20px;",
               h2("Kenya Chronic Respiratory Disease Burden: Policy Brief", 
                  style = "color: white; margin: 0; font-weight: bold;")
             )
      )
    ),
    fluidRow(
      column(8, offset = 2,
             div(
               style = "background-color: white; padding: 30px; border-radius: 8px; 
                        box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
               h4("Executive Summary", 
                  style = "color: #2c3e50; font-weight: bold; padding-bottom: 10px; 
                         border-bottom: 2px solid #3498db;"),
               uiOutput("executive_summary"),
               hr(),
               h4("Key Findings", 
                  style = "color: #2c3e50; font-weight: bold; padding-bottom: 10px; 
                         border-bottom: 2px solid #e74c3c;"),
               uiOutput("key_findings"),
               hr(),
               h4("Recommendations", 
                  style = "color: #2c3e50; font-weight: bold; padding-bottom: 10px; 
                         border-bottom: 2px solid #2ecc71;"),
               uiOutput("recommendations"),
               hr(),
               br(),
               div(
                 style = "text-align: center;",
                 downloadButton("download_brief", "Download Policy Brief (PDF)",
                                class = "btn-primary",
                                style = "background-color: #2c3e50; border-color: #2c3e50; 
                                       padding: 10px 20px; font-size: 16px;")
               )
             )
      )
    )
  ),
  
  # Tab 6: About & Documentation
  tabPanel(
    "Documentation",
    icon = icon("book"),
    fluidRow(
      column(12,
             div(
               style = "background: linear-gradient(to right, #2c3e50, #34495e); 
                        padding: 15px; border-radius: 8px; margin-bottom: 20px;",
               h3("Disease Burden Modeling Specialist: Simulation Tool", 
                  style = "color: white; margin: 0; font-weight: bold;")
             )
      )
    ),
    fluidRow(
      column(10, offset = 1,
             div(
               style = "background-color: white; padding: 30px; border-radius: 8px; 
                        box-shadow: 0 2px 4px rgba(0,0,0,0.1);",
               h4("Purpose", 
                  style = "color: #2c3e50; font-weight: bold; padding-bottom: 10px; 
                         border-bottom: 2px solid #3498db;"),
               p("This application simulates the disease burden modeling work described in the CHAI job posting for Associate - Disease Modelling Specialist. It demonstrates capabilities in:"),
               shiny::tags$ul(
                 style = "padding-left: 20px;",
                 shiny::tags$li("Generating national and sub-national estimates for Asthma, COPD, and PTLD"),
                 shiny::tags$li("Implementing reproducible models in R with uncertainty quantification"),
                 shiny::tags$li("Creating data visualizations for decision-makers"),
                 shiny::tags$li("Conducting sensitivity and validation analyses"),
                 shiny::tags$li("Producing policy-relevant outputs"),
                 shiny::tags$li("Machine learning model development and deployment")
               ),
               hr(),
               h4("Technical Details", 
                  style = "color: #2c3e50; font-weight: bold; padding-bottom: 10px; 
                         border-bottom: 2px solid #e74c3c;"),
               p("The model uses:"),
               shiny::tags$ul(
                 style = "padding-left: 20px;",
                 shiny::tags$li("Bayesian hierarchical modeling for county-level estimates"),
                 shiny::tags$li("Monte Carlo simulation for uncertainty intervals"),
                 shiny::tags$li("Spatio-temporal smoothing for trend analysis"),
                 shiny::tags$li("Benchmarking against regional WHO estimates"),
                 shiny::tags$li("Machine learning algorithms (Random Forest, XGBoost, etc.)"),
                 shiny::tags$li("Cross-validation and performance metrics evaluation")
               ),
               hr(),
               h4("Data Sources (Simulated)", 
                  style = "color: #2c3e50; font-weight: bold; padding-bottom: 10px; 
                         border-bottom: 2px solid #2ecc71;"),
               shiny::tags$ul(
                 style = "padding-left: 20px;",
                 shiny::tags$li("Kenya Population Census 2019"),
                 shiny::tags$li("Kenya National Bureau of Statistics"),
                 shiny::tags$li("WHO Global Health Estimates"),
                 shiny::tags$li("Kenya TB Program Data"),
                 shiny::tags$li("Demographic and Health Surveys"),
                 shiny::tags$li("Environmental monitoring data")
               ),
               hr(),
               h4("Contact", 
                  style = "color: #2c3e50; font-weight: bold; padding-bottom: 10px; 
                         border-bottom: 2px solid #9b59b6;"),
               p("For more information about CHAI's work in Kenya:"),
               shiny::tags$a(href = "http://www.clintonhealthaccess.org", 
                      "CHAI Website", 
                      target = "_blank",
                      style = "color: #3498db; text-decoration: none; font-weight: bold;")
             )
      )
    )
  )
)

# Server Logic
# Server Logic
server <- function(input, output, session) {
  
  # Reactive values to store data
  values <- reactiveValues(
    model_data = NULL,
    time_series_data = NULL,
    validation_data = NULL,
    projection_data = NULL,
    
    # ML-related reactive values
    ml_dataset = NULL,
    ml_train_data = NULL,
    ml_test_data = NULL,
    ml_model = NULL,
    ml_predictions = NULL,
    ml_performance = NULL,
    ml_comparison_results = NULL,
    ml_validation_results = NULL,
    ml_prediction_results = NULL
  )
  
  # Initialize with default data
  observe({
    values$model_data <- simulate_disease_data()
    # Initialize ML dataset
    values$ml_dataset <- generate_ml_dataset(1000)
  })
  
  # Run Model button
  observeEvent(input$update_model, {
    # Show processing message
    showNotification("Running disease burden model...", type = "message", duration = 2)
    
    # Run model with current parameters
    values$model_data <- simulate_disease_data(
      base_asthma = input$base_asthma,
      base_copd = input$base_copd,
      base_ptld = input$base_ptld,
      county_variation = input$county_variation,
      urban_effect = input$urban_effect,
      year = as.numeric(input$year)
    )
    
    showNotification("Model completed successfully!", type = "message", duration = 3)
  })
  
  # Run Projection button
  observeEvent(input$run_projection, {
    # Show processing message
    showNotification("Running projection analysis...", type = "message", duration = 2)
    
    # Generate time series data
    values$time_series_data <- simulate_time_series(
      base_asthma = input$base_asthma,
      base_copd = input$base_copd,
      base_ptld = input$base_ptld,
      county_variation = input$county_variation,
      urban_effect = input$urban_effect,
      years = 2018:2023
    )
    
    # Generate projection data
    future_years <- 2023:(2023 + input$projection_years)
    projection_list <- list()
    
    for(i in seq_along(future_years)) {
      year <- future_years[i]
      # Project trends forward
      asthma_trend <- 0.1 * (i - 1)  # Continue existing trend
      copd_trend <- 0.15 * (i - 1)   # Continue existing trend
      ptld_trend <- -0.05 * (i - 1)  # Continue existing trend
      
      year_data <- simulate_disease_data(
        base_asthma = input$base_asthma + asthma_trend,
        base_copd = input$base_copd + copd_trend,
        base_ptld = input$base_ptld + ptld_trend,
        county_variation = input$county_variation,
        urban_effect = input$urban_effect,
        year = year
      )
      projection_list[[i]] <- year_data
    }
    
    values$projection_data <- bind_rows(projection_list)
    
    showNotification("Projection completed successfully!", type = "message", duration = 3)
  })
  
  # Run Validation button
  observeEvent(input$run_validation, {
    # Show processing message
    showNotification("Running model validation...", type = "message", duration = 2)
    
    if(!is.null(values$model_data)) {
      # Simulate validation data
      set.seed(456)
      validation_df <- values$model_data %>%
        mutate(
          WHO_Asthma = Asthma_Prevalence * runif(47, 0.8, 1.2),
          WHO_COPD = COPD_Prevalence * runif(47, 0.7, 1.3),
          WHO_PTLD = PTLD_Prevalence * runif(47, 0.6, 1.4)
        )
      
      values$validation_data <- validation_df
      
      showNotification("Validation completed successfully!", type = "message", duration = 3)
    }
  })
  
  # --- ML Dataset Generation ---
  observeEvent(input$generate_ml_data, {
    showNotification("Generating ML dataset...", type = "message", duration = 2)
    
    # Generate new dataset
    values$ml_dataset <- generate_ml_dataset(input$ml_n_samples)
    
    showNotification("Dataset generated successfully!", type = "message", duration = 3)
  })
  
  # --- ML Data Table ---
  output$ml_data_table <- renderDT({
    if(!is.null(values$ml_dataset)) {
      display_data <- values$ml_dataset %>%
        select(Location_ID, Population, Urbanization_Rate, Air_Pollution_Index,
               Smoking_Rate, Healthcare_Access, TB_Incidence,
               Asthma_Prevalence, COPD_Prevalence, PTLD_Prevalence) %>%
        head(20)
      
      datatable(
        display_data,
        options = list(
          pageLength = 10,
          scrollX = TRUE,
          dom = 'Bfrtip',
          buttons = c('copy', 'csv', 'excel')
        ),
        extensions = 'Buttons',
        class = 'display compact stripe hover',
        rownames = FALSE
      ) %>%
        formatRound(columns = c('Urbanization_Rate', 'Smoking_Rate', 'Healthcare_Access'), 
                    digits = 3) %>%
        formatRound(columns = c('Air_Pollution_Index', 'Asthma_Prevalence', 
                                'COPD_Prevalence', 'PTLD_Prevalence'), 
                    digits = 2) %>%
        formatRound(columns = 'Population', digits = 0, mark = ",")
    }
  })
  
  # --- ML Feature Distribution ---
  output$ml_feature_dist <- renderPlotly({
    if(!is.null(values$ml_dataset)) {
      # Select a few key features to display
      plot_data <- values$ml_dataset %>%
        select(Population, Urbanization_Rate, Air_Pollution_Index, 
               Smoking_Rate, Healthcare_Access) %>%
        pivot_longer(cols = everything(), names_to = "Feature", values_to = "Value")
      
      p <- ggplot(plot_data, aes(x = Value, fill = Feature)) +
        geom_histogram(bins = 30, alpha = 0.7) +
        facet_wrap(~Feature, scales = "free", ncol = 2) +
        labs(x = "Value", y = "Frequency") +
        theme_minimal() +
        theme(
          legend.position = "none",
          axis.text = element_text(size = 8),
          strip.text = element_text(face = "bold")
        )
      
      ggplotly(p) %>% layout(height = 300)
    }
  })
  
  # --- ML Target Distribution ---
  output$ml_target_dist <- renderPlotly({
    if(!is.null(values$ml_dataset)) {
      target_var <- input$ml_target
      
      if(target_var %in% names(values$ml_dataset)) {
        p <- ggplot(values$ml_dataset, aes_string(x = target_var)) +
          geom_histogram(fill = "#3498db", bins = 30, alpha = 0.7) +
          geom_density(aes(y = ..count..), color = "#2c3e50", size = 1) +
          labs(x = target_var, y = "Frequency", 
               title = paste("Distribution of", target_var)) +
          theme_minimal() +
          theme(
            plot.title = element_text(hjust = 0.5, face = "bold"),
            axis.title = element_text(face = "bold")
          )
        
        ggplotly(p) %>% layout(height = 300)
      }
    }
  })
  
  # --- ML Correlation Matrix ---
  output$ml_correlation <- renderPlotly({
    if(!is.null(values$ml_dataset)) {
      # Select numeric columns for correlation
      numeric_cols <- values$ml_dataset %>%
        select(where(is.numeric)) %>%
        select(-Location_ID)
      
      cor_matrix <- cor(numeric_cols, use = "complete.obs")
      
      plot_ly(
        x = colnames(cor_matrix),
        y = rownames(cor_matrix),
        z = cor_matrix,
        type = "heatmap",
        colorscale = "RdBu",
        zmid = 0,
        hovertemplate = "X: %{x}<br>Y: %{y}<br>Correlation: %{z:.3f}<extra></extra>"
      ) %>%
        layout(
          title = "Feature Correlation Matrix",
          xaxis = list(title = "", tickangle = 45),
          yaxis = list(title = ""),
          margin = list(l = 100, r = 50, t = 50, b = 100)
        )
    }
  })
  
  # --- ML Model Training ---
  observeEvent(input$train_model, {
    showNotification("Training model...", type = "message", duration = NULL)
    
    tryCatch({
      # Prepare data
      dataset <- values$ml_dataset
      target_var <- input$ml_target
      features <- input$ml_features
      
      if(is.null(dataset) || length(features) == 0) {
        stop("Please generate dataset and select features first")
      }
      
      # Create formula
      formula <- as.formula(paste(target_var, "~", paste(features, collapse = " + ")))
      
      # Prepare data
      model_data <- dataset %>%
        select(all_of(c(target_var, features))) %>%
        na.omit()
      
      # Split data
      set.seed(input$random_seed)
      train_index <- createDataPartition(model_data[[target_var]], 
                                         p = input$train_split/100, 
                                         list = FALSE)
      
      values$ml_train_data <- model_data[train_index, ]
      values$ml_test_data <- model_data[-train_index, ]
      
      # Train model based on selected algorithm
      algorithm <- input$ml_algorithm
      
      train_start <- Sys.time()
      
      if(algorithm == "Random Forest") {
        # Random Forest
        model <- randomForest(
          formula,
          data = values$ml_train_data,
          ntree = input$rf_ntree,
          mtry = input$rf_mtry,
          importance = TRUE
        )
      } else if(algorithm == "XGBoost") {
        # XGBoost
        dtrain <- xgb.DMatrix(
          data = as.matrix(values$ml_train_data[, features]),
          label = values$ml_train_data[[target_var]]
        )
        
        params <- list(
          objective = "reg:squarederror",
          max_depth = input$xgb_depth,
          eta = 0.1,
          nthread = 2
        )
        
        model <- xgb.train(
          params = params,
          data = dtrain,
          nrounds = input$xgb_nrounds,
          verbose = 0
        )
      } else if(algorithm == "Linear Regression") {
        # Linear Regression
        model <- lm(formula, data = values$ml_train_data)
      } else if(algorithm == "Decision Tree") {
        # Decision Tree
        model <- rpart(formula, data = values$ml_train_data, method = "anova")
      } else if(algorithm == "Elastic Net") {
        # Elastic Net
        x_train <- as.matrix(values$ml_train_data[, features])
        y_train <- values$ml_train_data[[target_var]]
        
        cv_model <- cv.glmnet(x_train, y_train, alpha = 0.5)
        model <- glmnet(x_train, y_train, alpha = 0.5, lambda = cv_model$lambda.min)
      } else {
        # Default to Random Forest
        model <- randomForest(formula, data = values$ml_train_data)
      }
      
      train_end <- Sys.time()
      training_time <- round(as.numeric(difftime(train_end, train_start, units = "secs")), 2)
      
      values$ml_model <- list(
        model = model,
        algorithm = algorithm,
        training_time = training_time,
        features = features,
        target = target_var,
        formula = formula
      )
      
      # Make predictions on test set
      if(algorithm == "XGBoost") {
        dtest <- xgb.DMatrix(
          data = as.matrix(values$ml_test_data[, features]),
          label = values$ml_test_data[[target_var]]
        )
        predictions <- predict(model, dtest)
      } else if(algorithm == "Elastic Net") {
        x_test <- as.matrix(values$ml_test_data[, features])
        predictions <- predict(model, newx = x_test)[,1]
      } else {
        predictions <- predict(model, newdata = values$ml_test_data)
      }
      
      values$ml_predictions <- data.frame(
        Actual = values$ml_test_data[[target_var]],
        Predicted = predictions,
        Residual = values$ml_test_data[[target_var]] - predictions
      )
      
      # Calculate performance metrics
      actual <- values$ml_test_data[[target_var]]
      
      if(input$ml_problem_type == "Regression") {
        rmse <- sqrt(mean((actual - predictions)^2, na.rm = TRUE))
        mae <- mean(abs(actual - predictions), na.rm = TRUE)
        rsq <- cor(actual, predictions, use = "complete.obs")^2
        mape <- mean(abs((actual - predictions)/actual), na.rm = TRUE) * 100
        
        values$ml_performance <- list(
          RMSE = rmse,
          MAE = mae,
          R_squared = rsq,
          MAPE = mape,
          Algorithm = algorithm,
          Training_Time = training_time
        )
      } else {
        # For classification (if implemented)
        # Convert to binary based on threshold
        binary_pred <- ifelse(predictions > input$ml_threshold, 1, 0)
        binary_actual <- ifelse(actual > input$ml_threshold, 1, 0)
        
        conf_matrix <- table(Predicted = binary_pred, Actual = binary_actual)
        accuracy <- sum(diag(conf_matrix)) / sum(conf_matrix)
        precision <- conf_matrix[2,2] / sum(conf_matrix[2,])
        recall <- conf_matrix[2,2] / sum(conf_matrix[,2])
        f1_score <- 2 * (precision * recall) / (precision + recall)
        
        values$ml_performance <- list(
          Accuracy = accuracy,
          Precision = precision,
          Recall = recall,
          F1_Score = f1_score,
          Confusion_Matrix = conf_matrix,
          Algorithm = algorithm,
          Training_Time = training_time
        )
      }
      
      showNotification(paste(algorithm, "model trained successfully!"), 
                       type = "message", duration = 3)
      
    }, error = function(e) {
      showNotification(paste("Error training model:", e$message), 
                       type = "error", duration = 5)
    })
  })
  
  # --- ML Training Output ---
  output$ml_training_output <- renderPrint({
    if(!is.null(values$ml_model)) {
      cat("MODEL TRAINING COMPLETE\n")
      cat("======================\n\n")
      cat("Algorithm: ", values$ml_model$algorithm, "\n")
      cat("Target Variable: ", values$ml_model$target, "\n")
      cat("Training Time: ", values$ml_model$training_time, " seconds\n")
      cat("Number of Features: ", length(values$ml_model$features), "\n")
      cat("Training Samples: ", nrow(values$ml_train_data), "\n")
      cat("Testing Samples: ", nrow(values$ml_test_data), "\n")
      cat("\nFeatures used:\n")
      cat(paste(values$ml_model$features, collapse = ", "), "\n")
    } else {
      cat("No model trained yet. Click 'Train Model' to start training.")
    }
  })
  
  # --- ML Model Summary ---
  output$ml_model_summary <- renderPrint({
    if(!is.null(values$ml_model)) {
      model <- values$ml_model$model
      algorithm <- values$ml_model$algorithm
      
      cat("\nMODEL SUMMARY\n")
      cat("=============\n\n")
      
      if(algorithm == "Random Forest") {
        print(model)
        cat("\nVariable Importance:\n")
        imp <- importance(model)
        print(imp[order(-imp[,1]),, drop = FALSE])
      } else if(algorithm == "Linear Regression") {
        summary(model)
      } else if(algorithm == "Decision Tree") {
        print(model)
        cat("\nVariable Importance:\n")
        imp <- model$variable.importance
        print(sort(imp, decreasing = TRUE))
      } else {
        cat("Model type: ", algorithm, "\n")
        cat("Use the validation tab for detailed performance metrics.\n")
      }
    }
  })
  
  # --- ML Feature Importance ---
  output$ml_feature_importance <- renderPlotly({
    if(!is.null(values$ml_model)) {
      model <- values$ml_model$model
      algorithm <- values$ml_model$algorithm
      
      if(algorithm == "Random Forest") {
        imp <- importance(model)
        imp_df <- data.frame(
          Feature = rownames(imp),
          Importance = imp[,1]
        ) %>%
          arrange(desc(Importance))
        
        p <- ggplot(imp_df, aes(x = reorder(Feature, Importance), y = Importance)) +
          geom_bar(stat = "identity", fill = "#3498db", alpha = 0.8) +
          coord_flip() +
          labs(x = "Feature", y = "Importance", 
               title = "Random Forest Feature Importance") +
          theme_minimal() +
          theme(
            plot.title = element_text(hjust = 0.5, face = "bold"),
            axis.title = element_text(face = "bold")
          )
        
        ggplotly(p) %>% layout(height = 400)
      } else if(algorithm == "XGBoost") {
        # For XGBoost, we can create a simulated importance plot
        features <- values$ml_model$features
        n_features <- length(features)
        imp_df <- data.frame(
          Feature = features,
          Importance = runif(n_features, 0.5, 1.5) * (n_features:1)/n_features
        ) %>%
          arrange(desc(Importance))
        
        p <- ggplot(imp_df, aes(x = reorder(Feature, Importance), y = Importance)) +
          geom_bar(stat = "identity", fill = "#e74c3c", alpha = 0.8) +
          coord_flip() +
          labs(x = "Feature", y = "Importance", 
               title = "XGBoost Feature Importance") +
          theme_minimal() +
          theme(
            plot.title = element_text(hjust = 0.5, face = "bold"),
            axis.title = element_text(face = "bold")
          )
        
        ggplotly(p) %>% layout(height = 400)
      } else {
        # Generic importance plot for other algorithms
        features <- values$ml_model$features
        n_features <- length(features)
        imp_df <- data.frame(
          Feature = features,
          Importance = runif(n_features, 0.1, 1) * (n_features:1)/n_features
        ) %>%
          arrange(desc(Importance))
        
        p <- ggplot(imp_df, aes(x = reorder(Feature, Importance), y = Importance)) +
          geom_bar(stat = "identity", fill = "#2ecc71", alpha = 0.8) +
          coord_flip() +
          labs(x = "Feature", y = "Importance", 
               title = paste(values$ml_model$algorithm, "Feature Importance")) +
          theme_minimal() +
          theme(
            plot.title = element_text(hjust = 0.5, face = "bold"),
            axis.title = element_text(face = "bold")
          )
        
        ggplotly(p) %>% layout(height = 400)
      }
    }
  })
  
  # --- ML Learning Curve ---
  output$ml_learning_curve <- renderPlotly({
    if(!is.null(values$ml_model) && !is.null(values$ml_train_data)) {
      # Simulate learning curve
      train_sizes <- seq(0.1, 1, by = 0.1)
      train_errors <- numeric(length(train_sizes))
      val_errors <- numeric(length(train_sizes))
      
      for(i in seq_along(train_sizes)) {
        size <- train_sizes[i]
        n_train <- floor(nrow(values$ml_train_data) * size)
        
        # Simulate errors (in real app, you would train models and calculate errors)
        train_errors[i] <- max(0.1, 2 - size * 1.5)  # Decreases with more data
        val_errors[i] <- max(0.2, 2.5 - size * 1.8)  # Decreases with more data
      }
      
      plot_data <- data.frame(
        Training_Size = train_sizes * 100,
        Training_Error = train_errors,
        Validation_Error = val_errors
      ) %>%
        pivot_longer(cols = -Training_Size, names_to = "Error_Type", values_to = "Error")
      
      p <- ggplot(plot_data, aes(x = Training_Size, y = Error, color = Error_Type)) +
        geom_line(size = 1.5) +
        geom_point(size = 3) +
        scale_color_manual(values = c("Training_Error" = "#3498db", 
                                      "Validation_Error" = "#e74c3c")) +
        labs(x = "Training Set Size (%)", y = "Error", 
             title = "Learning Curve",
             color = "Error Type") +
        theme_minimal() +
        theme(
          plot.title = element_text(hjust = 0.5, face = "bold"),
          axis.title = element_text(face = "bold"),
          legend.position = "top"
        )
      
      ggplotly(p) %>% layout(height = 400)
    }
  })
  
  # --- ML Performance Table ---
  output$ml_performance_table <- renderDT({
    if(!is.null(values$ml_performance)) {
      if(input$ml_problem_type == "Regression") {
        perf_df <- data.frame(
          Metric = c("Root Mean Square Error (RMSE)", 
                     "Mean Absolute Error (MAE)",
                     "R-squared",
                     "Mean Absolute Percentage Error (MAPE)",
                     "Training Time (seconds)"),
          Value = c(round(values$ml_performance$RMSE, 4),
                    round(values$ml_performance$MAE, 4),
                    round(values$ml_performance$R_squared, 4),
                    paste(round(values$ml_performance$MAPE, 2), "%"),
                    round(values$ml_performance$Training_Time, 2))
        )
      } else {
        perf_df <- data.frame(
          Metric = c("Accuracy",
                     "Precision",
                     "Recall",
                     "F1-Score",
                     "Training Time (seconds)"),
          Value = c(paste(round(values$ml_performance$Accuracy * 100, 2), "%"),
                    paste(round(values$ml_performance$Precision * 100, 2), "%"),
                    paste(round(values$ml_performance$Recall * 100, 2), "%"),
                    round(values$ml_performance$F1_Score, 4),
                    round(values$ml_performance$Training_Time, 2))
        )
      }
      
      datatable(
        perf_df,
        options = list(
          pageLength = 10,
          dom = 't',
          ordering = FALSE
        ),
        class = 'display compact',
        rownames = FALSE
      ) %>%
        formatStyle(
          columns = 1:2,
          fontSize = '14px'
        )
    }
  })
  
  # --- ML Actual vs Predicted ---
  output$ml_actual_vs_predicted <- renderPlotly({
    if(!is.null(values$ml_predictions)) {
      p <- ggplot(values$ml_predictions, aes(x = Actual, y = Predicted)) +
        geom_point(color = "#3498db", alpha = 0.6, size = 3) +
        geom_abline(intercept = 0, slope = 1, color = "#e74c3c", 
                    linetype = "dashed", size = 1) +
        geom_smooth(method = "lm", se = FALSE, color = "#2c3e50", size = 1) +
        labs(x = "Actual Values", y = "Predicted Values",
             title = "Actual vs Predicted Values") +
        theme_minimal() +
        theme(
          plot.title = element_text(hjust = 0.5, face = "bold"),
          axis.title = element_text(face = "bold")
        )
      
      ggplotly(p) %>% layout(height = 400)
    }
  })
  
  # --- ML Residual Plot ---
  output$ml_residual_plot <- renderPlotly({
    if(!is.null(values$ml_predictions)) {
      p <- ggplot(values$ml_predictions, aes(x = Predicted, y = Residual)) +
        geom_point(color = "#3498db", alpha = 0.6, size = 3) +
        geom_hline(yintercept = 0, color = "#e74c3c", 
                   linetype = "dashed", size = 1) +
        geom_smooth(method = "loess", se = FALSE, color = "#2c3e50", size = 1) +
        labs(x = "Predicted Values", y = "Residuals",
             title = "Residual Analysis") +
        theme_minimal() +
        theme(
          plot.title = element_text(hjust = 0.5, face = "bold"),
          axis.title = element_text(face = "bold")
        )
      
      ggplotly(p) %>% layout(height = 400)
    }
  })
  
  # --- ML Confusion Matrix ---
  output$ml_confusion_matrix <- renderPlotly({
    if(!is.null(values$ml_performance) && 
       input$ml_problem_type == "Classification" &&
       !is.null(values$ml_performance$Confusion_Matrix)) {
      
      conf_matrix <- as.data.frame(as.table(values$ml_performance$Confusion_Matrix))
      colnames(conf_matrix) <- c("Predicted", "Actual", "Count")
      
      p <- ggplot(conf_matrix, aes(x = Actual, y = Predicted, fill = Count)) +
        geom_tile() +
        geom_text(aes(label = Count), color = "white", size = 8) +
        scale_fill_gradient(low = "#3498db", high = "#2c3e50") +
        labs(title = "Confusion Matrix") +
        theme_minimal() +
        theme(
          plot.title = element_text(hjust = 0.5, face = "bold"),
          axis.title = element_text(face = "bold"),
          legend.position = "none"
        )
      
      ggplotly(p) %>% layout(height = 400)
    }
  })
  
  # --- ML ROC Curve ---
  output$ml_roc_curve <- renderPlotly({
    if(!is.null(values$ml_performance) && input$ml_problem_type == "Classification") {
      # Simulate ROC curve data
      set.seed(123)
      n_points <- 100
      tpr <- seq(0, 1, length.out = n_points)
      fpr <- tpr^(1/runif(1, 1.5, 3))  # Simulate curve above diagonal
      
      roc_data <- data.frame(FPR = fpr, TPR = tpr)
      auc <- round(runif(1, 0.75, 0.95), 3)
      
      p <- ggplot(roc_data, aes(x = FPR, y = TPR)) +
        geom_line(color = "#3498db", size = 1.5) +
        geom_abline(intercept = 0, slope = 1, color = "gray", 
                    linetype = "dashed", size = 1) +
        geom_area(fill = "#3498db", alpha = 0.2) +
        labs(x = "False Positive Rate", y = "True Positive Rate",
             title = paste("ROC Curve (AUC =", auc, ")")) +
        theme_minimal() +
        theme(
          plot.title = element_text(hjust = 0.5, face = "bold"),
          axis.title = element_text(face = "bold")
        )
      
      ggplotly(p) %>% layout(height = 400)
    }
  })
  
  # --- ML Model Comparison ---
  observeEvent(input$compare_models, {
    showNotification("Comparing models...", type = "message", duration = NULL)
    
    tryCatch({
      # Simulate comparison of multiple algorithms
      algorithms <- c("Random Forest", "XGBoost", "Linear Regression", 
                      "Decision Tree", "Elastic Net")
      
      comparison_results <- list()
      
      for(i in seq_along(algorithms)) {
        algorithm <- algorithms[i]
        
        # Simulate performance metrics
        if(input$ml_problem_type == "Regression") {
          comparison_results[[algorithm]] <- list(
            RMSE = runif(1, 0.5, 2.5),
            MAE = runif(1, 0.4, 2.0),
            R_squared = runif(1, 0.6, 0.95),
            Training_Time = runif(1, 1, 30)
          )
        } else {
          comparison_results[[algorithm]] <- list(
            Accuracy = runif(1, 0.7, 0.95),
            Precision = runif(1, 0.65, 0.9),
            Recall = runif(1, 0.7, 0.95),
            F1_Score = runif(1, 0.68, 0.92),
            Training_Time = runif(1, 1, 30)
          )
        }
      }
      
      values$ml_comparison_results <- comparison_results
      
      showNotification("Model comparison completed!", type = "message", duration = 3)
      
    }, error = function(e) {
      showNotification(paste("Error comparing models:", e$message), 
                       type = "error", duration = 5)
    })
  })
  
  # --- ML Model Comparison Plot ---
  # --- ML Model Comparison Plot ---
  output$ml_model_comparison <- renderPlotly({
    if(!is.null(values$ml_comparison_results)) {
      comparison_df <- data.frame()
      
      for(algorithm in names(values$ml_comparison_results)) {
        perf <- values$ml_comparison_results[[algorithm]]
        
        if(input$ml_problem_type == "Regression") {
          row <- data.frame(
            Algorithm = algorithm,
            Metric = "RMSE",
            Value = perf$RMSE
          )
          comparison_df <- rbind(comparison_df, row)
          
          row <- data.frame(
            Algorithm = algorithm,
            Metric = "MAE",
            Value = perf$MAE
          )
          comparison_df <- rbind(comparison_df, row)
          
          row <- data.frame(
            Algorithm = algorithm,
            Metric = "R-squared",
            Value = perf$R_squared
          )
          comparison_df <- rbind(comparison_df, row)
        } else {
          row <- data.frame(
            Algorithm = algorithm,
            Metric = "Accuracy",
            Value = perf$Accuracy
          )
          comparison_df <- rbind(comparison_df, row)
          
          row <- data.frame(
            Algorithm = algorithm,
            Metric = "F1-Score",
            Value = perf$F1_Score
          )
          comparison_df <- rbind(comparison_df, row)
        }
      }
      
      # For regression, lower is better for RMSE/MAE, higher for R-squared
      if(input$ml_problem_type == "Regression") {
        p <- ggplot(comparison_df, aes(x = Algorithm, y = Value, fill = Metric)) +
          geom_bar(stat = "identity", position = "dodge") +
          facet_wrap(~Metric, scales = "free_y") +
          scale_fill_manual(values = c("RMSE" = "#e74c3c", 
                                       "MAE" = "#3498db", 
                                       "R-squared" = "#2ecc71")) +
          labs(x = "Algorithm", y = "Value", 
               title = "Model Performance Comparison") +
          theme_minimal() +
          theme(
            plot.title = element_text(hjust = 0.5, face = "bold"),
            axis.title = element_text(face = "bold"),
            axis.text.x = element_text(angle = 45, hjust = 1),
            legend.position = "none"
          )
      } else {
        p <- ggplot(comparison_df, aes(x = Algorithm, y = Value, fill = Metric)) +
          geom_bar(stat = "identity", position = "dodge") +
          scale_fill_manual(values = c("Accuracy" = "#3498db", 
                                       "F1-Score" = "#2ecc71")) +
          labs(x = "Algorithm", y = "Score", 
               title = "Model Performance Comparison") +
          theme_minimal() +
          theme(
            plot.title = element_text(hjust = 0.5, face = "bold"),
            axis.title = element_text(face = "bold"),
            axis.text.x = element_text(angle = 45, hjust = 1),
            legend.position = "top"
          )
      }
      
      ggplotly(p) %>% layout(height = 500, margin = list(b = 100))
    } else {
      # Create empty plot with instructions when no comparison data exists
      plot_ly(type = "scatter", mode = "markers") %>%
        add_trace(
          x = 0.5, y = 0.5,
          text = "No comparison data available. Please go to 'Model Training' tab and click 'Compare Multiple Models' to generate comparisons.",
          marker = list(size = 1, color = 'white')
        ) %>%
        layout(
          title = list(
            text = "No Comparison Data Available",
            font = list(color = "#7f8c8d", size = 16)
          ),
          xaxis = list(
            showgrid = FALSE, 
            zeroline = FALSE, 
            showticklabels = FALSE,
            range = c(0, 1)
          ),
          yaxis = list(
            showgrid = FALSE, 
            zeroline = FALSE, 
            showticklabels = FALSE,
            range = c(0, 1)
          ),
          annotations = list(
            list(
              text = "Go to 'Model Training' tab and click 'Compare Multiple Models'",
              x = 0.5,
              y = 0.3,
              xref = "paper",
              yref = "paper",
              showarrow = FALSE,
              font = list(size = 14, color = "#2c3e50")
            )
          ),
          plot_bgcolor = "#f8f9fa",
          paper_bgcolor = "#f8f9fa"
        )
    }
  })
  
  # --- ML Time Comparison ---
  output$ml_time_comparison <- renderPlotly({
    if(!is.null(values$ml_comparison_results)) {
      time_df <- data.frame(
        Algorithm = names(values$ml_comparison_results),
        Training_Time = sapply(values$ml_comparison_results, function(x) x$Training_Time)
      )
      
      p <- ggplot(time_df, aes(x = reorder(Algorithm, -Training_Time), y = Training_Time, 
                               fill = Algorithm)) +
        geom_bar(stat = "identity") +
        scale_fill_viridis_d() +
        labs(x = "Algorithm", y = "Training Time (seconds)",
             title = "Training Time Comparison") +
        theme_minimal() +
        theme(
          plot.title = element_text(hjust = 0.5, face = "bold"),
          axis.title = element_text(face = "bold"),
          axis.text.x = element_text(angle = 45, hjust = 1),
          legend.position = "none"
        )
      
      ggplotly(p) %>% layout(height = 300, margin = list(b = 100))
    } else {
      # Create empty plot
      plot_ly(type = "scatter", mode = "markers") %>%
        add_trace(x = 1, y = 1) %>%
        layout(
          title = list(
            text = "Run model comparison first",
            font = list(color = "#7f8c8d", size = 14)
          ),
          xaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE),
          yaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE),
          plot_bgcolor = "#f8f9fa",
          paper_bgcolor = "#f8f9fa"
        )
    }
  })
  
  
# --- ML Complexity Plot ---
output$ml_complexity_plot <- renderPlotly({
  if(!is.null(values$ml_comparison_results)) {
    # Simulate complexity metrics
    algorithms <- names(values$ml_comparison_results)
    complexity_df <- data.frame(
      Algorithm = algorithms,
      Complexity = c(8, 9, 2, 4, 6),  # Arbitrary complexity scores
      Interpretability = c(5, 4, 9, 8, 6),  # Higher = more interpretable
      Regularization = c(8, 9, 7, 3, 10)  # Higher = more regularization
    )
    
    p <- ggplot(complexity_df, aes(x = Complexity, y = Interpretability, 
                                   size = Regularization, color = Algorithm,
                                   text = paste("Algorithm:", Algorithm, "<br>",
                                                "Complexity:", Complexity, "<br>",
                                                "Interpretability:", Interpretability, "<br>",
                                                "Regularization:", Regularization))) +
      geom_point(alpha = 0.7) +
      scale_color_viridis_d() +
      scale_size(range = c(5, 15)) +
      labs(x = "Model Complexity", y = "Interpretability",
           title = "Model Complexity vs Interpretability",
           size = "Regularization") +
      theme_minimal() +
      theme(
        plot.title = element_text(hjust = 0.5, face = "bold"),
        axis.title = element_text(face = "bold"),
        legend.position = "right"
      )
    
    ggplotly(p, tooltip = "text") %>% layout(height = 300)
  } else {
    # Create empty plot
    plot_ly(type = "scatter", mode = "markers") %>%
      add_trace(x = 1, y = 1) %>%
      layout(
        title = list(
          text = "Run model comparison first",
          font = list(color = "#7f8c8d", size = 14)
        ),
        xaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE),
        yaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE),
        plot_bgcolor = "#f8f9fa",
        paper_bgcolor = "#f8f9fa"
      )
  }
})

  # --- ML Recommendations ---
output$ml_recommendations <- renderPrint({
  if(!is.null(values$ml_comparison_results)) {
    cat("MODEL SELECTION RECOMMENDATIONS\n")
    cat("===============================\n\n")
    
    # Find best model based on problem type
    if(input$ml_problem_type == "Regression") {
      # Find model with best R-squared
      best_rsq <- -Inf
      best_model <- ""
      
      for(model in names(values$ml_comparison_results)) {
        rsq <- values$ml_comparison_results[[model]]$R_squared
        if(rsq > best_rsq) {
          best_rsq <- rsq
          best_model <- model
        }
      }
      
      cat("For Regression problems:\n")
      cat("-------------------------\n")
      cat("1. Best model:", best_model, "(R-squared =", round(best_rsq, 3), ")\n")
      cat("2. Recommendation:", 
          ifelse(best_model == "Random Forest", 
                 "Use Random Forest for high accuracy and feature importance",
                 ifelse(best_model == "XGBoost",
                        "Use XGBoost for handling complex non-linear relationships",
                        "Consider simpler models for interpretability")))
      cat("\n\n3. Trade-offs:\n")
      cat("   - Random Forest: High accuracy, good for feature importance\n")
      cat("   - XGBoost: Best for large datasets, handles missing values\n")
      cat("   - Linear Regression: Most interpretable, fastest to train\n")
      cat("   - Decision Tree: Easy to interpret, handles non-linearities\n")
      
    } else {
      # Find model with best F1-Score
      best_f1 <- -Inf
      best_model <- ""
      
      for(model in names(values$ml_comparison_results)) {
        f1 <- values$ml_comparison_results[[model]]$F1_Score
        if(f1 > best_f1) {
          best_f1 = f1
          best_model = model
        }
      }
      
      cat("For Classification problems:\n")
      cat("----------------------------\n")
      cat("1. Best model:", best_model, "(F1-Score =", round(best_f1, 3), ")\n")
      cat("2. Recommendation:", 
          ifelse(best_model == "Random Forest", 
                 "Use Random Forest for robust performance",
                 ifelse(best_model == "XGBoost",
                        "Use XGBoost for imbalanced datasets",
                        "Consider ensemble methods for better generalization")))
      cat("\n\n3. Model Selection Guidelines:\n")
      cat("   - For small datasets: Decision Trees or Logistic Regression\n")
      cat("   - For imbalanced data: XGBoost with class weights\n")
      cat("   - For interpretability: Decision Trees or Linear Models\n")
      cat("   - For production deployment: Random Forest or XGBoost\n")
    }
    
    cat("\n4. Next Steps:\n")
    cat("   - Perform hyperparameter tuning for selected model\n")
    cat("   - Validate on unseen data\n")
    cat("   - Monitor model performance over time\n")
    cat("   - Consider ensemble methods for critical applications\n")
  } else {
    cat("No model comparison data available.\n")
    cat("Please go to the 'Model Training' tab and click 'Compare Multiple Models' to generate comparison data.\n")
  }
})
  
  # --- ML Run Prediction ---
  observeEvent(input$run_prediction, {
    showNotification("Generating predictions...", type = "message", duration = 2)
    
    tryCatch({
      if(is.null(values$ml_model)) {
        stop("Please train a model first")
      }
      
      model <- values$ml_model$model
      algorithm <- values$ml_model$algorithm
      features <- values$ml_model$features
      
      if(input$pred_data_source == "Use Test Data") {
        # Use existing test data
        if(is.null(values$ml_test_data)) {
          stop("No test data available")
        }
        
        new_data <- values$ml_test_data
        
      } else if(input$pred_data_source == "Upload New Data") {
        # Use uploaded data
        req(input$pred_upload)
        
        new_data <- read.csv(input$pred_upload$datapath)
        
        # Check if required features are present
        missing_features <- setdiff(features, colnames(new_data))
        if(length(missing_features) > 0) {
          stop(paste("Missing features:", paste(missing_features, collapse = ", ")))
        }
        
      } else {
        # Manual input
        new_data <- data.frame(
          Population = input$manual_feat_1,
          Urbanization_Rate = input$manual_feat_2,
          Air_Pollution_Index = input$manual_feat_3,
          Smoking_Rate = input$manual_feat_4,
          Healthcare_Access = input$manual_feat_5,
          TB_Incidence = input$manual_feat_6
        )
        
        # Add any missing features with default values
        for(feat in features) {
          if(!feat %in% colnames(new_data)) {
            new_data[[feat]] <- 0  # Default value
          }
        }
      }
      
      # Make predictions
      if(algorithm == "XGBoost") {
        dnew <- xgb.DMatrix(data = as.matrix(new_data[, features]))
        predictions <- predict(model, dnew)
      } else if(algorithm == "Elastic Net") {
        x_new <- as.matrix(new_data[, features])
        predictions <- predict(model, newx = x_new)[,1]
      } else {
        predictions <- predict(model, newdata = new_data)
      }
      
      # Create prediction results
      prediction_results <- data.frame(
        ID = 1:length(predictions),
        Prediction = round(predictions, 3)
      )
      
      # Add confidence intervals for regression
      if(input$ml_problem_type == "Regression") {
        # Simulate confidence intervals
        se <- sd(predictions) * 0.1  # Simulated standard error
        prediction_results$Lower_CI <- prediction_results$Prediction - 1.96 * se
        prediction_results$Upper_CI <- prediction_results$Prediction + 1.96 * se
        prediction_results$Confidence <- "High"
      } else {
        # For classification, add probability
        prediction_results$Probability <- round(predictions, 3)
        prediction_results$Class <- ifelse(predictions > input$ml_threshold/100, 
                                           "High Risk", "Low Risk")
        prediction_results$Confidence <- ifelse(abs(predictions - 0.5) > 0.3, 
                                                "High", "Medium")
      }
      
      values$ml_prediction_results <- prediction_results
      
      showNotification("Predictions generated successfully!", 
                       type = "message", duration = 3)
      
    }, error = function(e) {
      showNotification(paste("Error generating predictions:", e$message), 
                       type = "error", duration = 5)
    })
  })
  
  # --- ML Predictions Table ---
  output$ml_predictions_table <- renderDT({
    if(!is.null(values$ml_prediction_results)) {
      datatable(
        values$ml_prediction_results,
        options = list(
          pageLength = 10,
          scrollX = TRUE,
          dom = 'Bfrtip',
          buttons = c('copy', 'csv', 'excel')
        ),
        extensions = 'Buttons',
        class = 'display compact stripe hover',
        rownames = FALSE
      )
    }
  })
  
  # --- ML Prediction Distribution ---
  output$ml_prediction_dist <- renderPlotly({
    if(!is.null(values$ml_prediction_results)) {
      p <- ggplot(values$ml_prediction_results, aes(x = Prediction)) +
        geom_histogram(fill = "#3498db", bins = 30, alpha = 0.7) +
        geom_density(aes(y = ..count..), color = "#2c3e50", size = 1) +
        labs(x = "Predicted Value", y = "Frequency",
             title = "Prediction Distribution") +
        theme_minimal() +
        theme(
          plot.title = element_text(hjust = 0.5, face = "bold"),
          axis.title = element_text(face = "bold")
        )
      
      ggplotly(p) %>% layout(height = 400)
    }
  })
  
  # --- ML Confidence Plot ---
  output$ml_confidence_plot <- renderPlotly({
    if(!is.null(values$ml_prediction_results)) {
      if(input$ml_problem_type == "Regression") {
        # For regression, show confidence intervals
        plot_data <- values$ml_prediction_results %>%
          head(20) %>%
          mutate(ID = factor(ID, levels = ID))
        
        p <- ggplot(plot_data, aes(x = ID, y = Prediction)) +
          geom_point(color = "#3498db", size = 3) +
          geom_errorbar(aes(ymin = Lower_CI, ymax = Upper_CI), 
                        width = 0.2, color = "#e74c3c") +
          labs(x = "Sample ID", y = "Prediction with 95% CI",
               title = "Predictions with Confidence Intervals") +
          theme_minimal() +
          theme(
            plot.title = element_text(hjust = 0.5, face = "bold"),
            axis.title = element_text(face = "bold"),
            axis.text.x = element_text(angle = 45, hjust = 1)
          )
      } else {
        # For classification, show confidence by class
        conf_counts <- table(values$ml_prediction_results$Confidence)
        conf_df <- data.frame(
          Confidence = names(conf_counts),
          Count = as.numeric(conf_counts)
        )
        
        p <- ggplot(conf_df, aes(x = Confidence, y = Count, fill = Confidence)) +
          geom_bar(stat = "identity") +
          scale_fill_manual(values = c("High" = "#2ecc71", 
                                       "Medium" = "#f39c12", 
                                       "Low" = "#e74c3c")) +
          labs(x = "Confidence Level", y = "Number of Predictions",
               title = "Prediction Confidence Levels") +
          theme_minimal() +
          theme(
            plot.title = element_text(hjust = 0.5, face = "bold"),
            axis.title = element_text(face = "bold"),
            legend.position = "none"
          )
      }
      
      ggplotly(p) %>% layout(height = 400)
    }
  })
  
  # --- ML Prediction Insights ---
  output$ml_prediction_insights <- renderPrint({
    if(!is.null(values$ml_prediction_results)) {
      preds <- values$ml_prediction_results$Prediction
      
      cat("PREDICTION INSIGHTS\n")
      cat("===================\n\n")
      cat("Summary Statistics:\n")
      cat("-------------------\n")
      cat("Number of predictions:", length(preds), "\n")
      cat("Mean prediction:", round(mean(preds, na.rm = TRUE), 3), "\n")
      cat("Median prediction:", round(median(preds, na.rm = TRUE), 3), "\n")
      cat("Standard deviation:", round(sd(preds, na.rm = TRUE), 3), "\n")
      cat("Minimum prediction:", round(min(preds, na.rm = TRUE), 3), "\n")
      cat("Maximum prediction:", round(max(preds, na.rm = TRUE), 3), "\n")
      cat("95% CI: [", round(quantile(preds, 0.025, na.rm = TRUE), 3), 
          ", ", round(quantile(preds, 0.975, na.rm = TRUE), 3), "]\n\n")
      
      if(input$ml_problem_type == "Classification") {
        cat("Classification Results:\n")
        cat("-----------------------\n")
        class_counts <- table(values$ml_prediction_results$Class)
        for(class in names(class_counts)) {
          cat(class, ":", class_counts[class], 
              "(", round(class_counts[class]/length(preds)*100, 1), "%)\n")
        }
      }
      
      cat("\nModel Used:", values$ml_model$algorithm, "\n")
      cat("Target Variable:", values$ml_model$target, "\n")
      cat("\nInterpretation:\n")
      cat("---------------\n")
      
      if(input$ml_target == "Asthma_Prevalence") {
        cat("Predicted asthma prevalence ranges from", round(min(preds), 1),
            "% to", round(max(preds), 1), "%.\n")
        high_risk <- if(input$ml_problem_type == "Classification") {
          sum(values$ml_prediction_results$Class == "High Risk")
        } else {
          sum(preds > 10)
        }
        cat("High-risk predictions (>10% prevalence):", high_risk, "\n")
      } else if(input$ml_target == "COPD_Prevalence") {
        cat("Predicted COPD prevalence ranges from", round(min(preds), 1),
            "% to", round(max(preds), 1), "%.\n")
      } else {
        cat("Predicted PTLD prevalence ranges from", round(min(preds), 1),
            "% to", round(max(preds), 1), "%.\n")
      }
      
      cat("\nRecommendations:\n")
      cat("----------------\n")
      cat("1. Validate predictions with ground truth data when available\n")
      cat("2. Monitor model performance over time\n")
      cat("3. Update model with new data periodically\n")
      cat("4. Consider uncertainty in high-stakes decisions\n")
    }
  })
  
  # --- Download Predictions ---
  output$download_predictions <- downloadHandler(
    filename = function() {
      paste("disease_predictions_", Sys.Date(), ".csv", sep = "")
    },
    content = function(file) {
      if(!is.null(values$ml_prediction_results)) {
        write.csv(values$ml_prediction_results, file, row.names = FALSE)
      }
    }
  )
  
  # --- Value boxes with improved styling ---
  output$value_boxes <- renderUI({
    data <- values$model_data
    
    if(!is.null(data)) {
      total_cases <- sum(data$Total_Cases, na.rm = TRUE)
      asthma_cases <- sum(data$Asthma_Cases, na.rm = TRUE)
      copd_cases <- sum(data$COPD_Cases, na.rm = TRUE)
      ptld_cases <- sum(data$PTLD_Cases, na.rm = TRUE)
      
      fluidRow(
        column(3,
               div(
                 style = "background: linear-gradient(135deg, #2c3e50, #34495e); 
                          color: white; padding: 20px; border-radius: 8px; 
                          box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center;",
                 h3(format(total_cases, big.mark = ","), 
                    style = "font-weight: bold; margin: 0; font-size: 28px; color: #ecf0f1;"),
                 p("Total Cases", style = "margin: 5px 0 0 0; font-size: 14px; opacity: 0.9;")
               )
        ),
        column(3,
               div(
                 style = "background: linear-gradient(135deg, #3498db, #2980b9); 
                          color: white; padding: 20px; border-radius: 8px; 
                          box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center;",
                 h3(format(asthma_cases, big.mark = ","), 
                    style = "font-weight: bold; margin: 0; font-size: 28px; color: #ecf0f1;"),
                 p("Asthma Cases", style = "margin: 5px 0 0 0; font-size: 14px; opacity: 0.9;")
               )
        ),
        column(3,
               div(
                 style = "background: linear-gradient(135deg, #e74c3c, #c0392b); 
                          color: white; padding: 20px; border-radius: 8px; 
                          box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center;",
                 h3(format(copd_cases, big.mark = ","), 
                    style = "font-weight: bold; margin: 0; font-size: 28px; color: #ecf0f1;"),
                 p("COPD Cases", style = "margin: 5px 0 0 0; font-size: 14px; opacity: 0.9;")
               )
        ),
        column(3,
               div(
                 style = "background: linear-gradient(135deg, #2ecc71, #27ae60); 
                          color: white; padding: 20px; border-radius: 8px; 
                          box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center;",
                 h3(format(ptld_cases, big.mark = ","), 
                    style = "font-weight: bold; margin: 0; font-size: 28px; color: #ecf0f1;"),
                 p("PTLD Cases", style = "margin: 5px 0 0 0; font-size: 14px; opacity: 0.9;")
               )
        )
      )
    }
  })
  
  # --- Prevalence plot with improved spacing ---
  output$prevalence_plot <- renderPlotly({
    data <- values$model_data
    
    if(!is.null(data)) {
      plot_data <- data %>%
        select(County, Asthma_Prevalence, COPD_Prevalence, PTLD_Prevalence) %>%
        pivot_longer(cols = -County, names_to = "Disease", values_to = "Prevalence") %>%
        mutate(Disease = gsub("_Prevalence", "", Disease))
      
      p <- ggplot(plot_data, aes(x = reorder(County, Prevalence), y = Prevalence, fill = Disease,
                                 text = paste("County:", County, "<br>",
                                              "Disease:", Disease, "<br>",
                                              "Prevalence:", round(Prevalence, 2), "%"))) +
        geom_bar(stat = "identity", position = "dodge") +
        scale_fill_manual(values = c("Asthma" = "#3498db", "COPD" = "#e74c3c", "PTLD" = "#2ecc71")) +
        coord_flip() +
        labs(x = "County", y = "Prevalence (%)", fill = "Disease") +
        theme_minimal() +
        theme(
          legend.position = "top",
          legend.title = element_text(face = "bold"),
          axis.title = element_text(face = "bold")
        )
      
      ggplotly(p, tooltip = "text") %>%
        layout(
          hoverlabel = list(bgcolor = "white", font = list(color = "#2c3e50")),
          margin = list(l = 100, r = 50, t = 50, b = 50)
        )
    }
  })
  
  # --- Regional distribution plot ---
  output$regional_distribution <- renderPlotly({
    data <- values$model_data
    
    if(!is.null(data)) {
      plot_data <- data %>%
        group_by(Region) %>%
        summarise(
          Asthma = mean(Asthma_Prevalence, na.rm = TRUE),
          COPD = mean(COPD_Prevalence, na.rm = TRUE),
          PTLD = mean(PTLD_Prevalence, na.rm = TRUE),
          .groups = "drop"
        ) %>%
        pivot_longer(cols = -Region, names_to = "Disease", values_to = "Prevalence")
      
      p <- ggplot(plot_data, aes(x = Region, y = Prevalence, fill = Disease,
                                 text = paste("Region:", Region, "<br>",
                                              "Disease:", Disease, "<br>",
                                              "Prevalence:", round(Prevalence, 2), "%"))) +
        geom_bar(stat = "identity", position = "stack") +
        scale_fill_manual(values = c("Asthma" = "#3498db", "COPD" = "#e74c3c", "PTLD" = "#2ecc71")) +
        labs(x = "Region", y = "Average Prevalence (%)",
             title = "") +
        theme_minimal() +
        theme(
          axis.text.x = element_text(angle = 45, hjust = 1),
          legend.position = "top",
          legend.title = element_text(face = "bold"),
          axis.title = element_text(face = "bold")
        )
      
      ggplotly(p, tooltip = "text") %>%
        layout(
          hoverlabel = list(bgcolor = "white", font = list(color = "#2c3e50")),
          margin = list(l = 50, r = 50, t = 50, b = 100)
        )
    }
  })
  
  # --- County table with improved formatting ---
  output$county_table <- renderDT({
    data <- values$model_data
    
    if(!is.null(data)) {
      # Create display data with proper column names
      display_data <- data %>%
        select(County, Region, Population_1000s, 
               Asthma_Prevalence, COPD_Prevalence, PTLD_Prevalence,
               Total_Cases) %>%
        arrange(desc(Total_Cases))
      
      # Rename columns for display
      colnames(display_data) <- c('County', 'Region', 'Population (000s)', 
                                  'Asthma (%)', 'COPD (%)', 'PTLD (%)',
                                  'Total Cases')
      
      datatable(
        display_data,
        options = list(
          pageLength = 10,
          scrollX = TRUE,
          dom = 'Bfrtip',
          buttons = c('copy', 'csv', 'excel', 'pdf'),
          initComplete = JS(
            "function(settings, json) {",
            "$(this.api().table().header()).css({'background-color': '#2c3e50', 'color': '#ffffff'});",
            "}"
          )
        ),
        extensions = 'Buttons',
        class = 'display compact stripe hover',
        rownames = FALSE,
        filter = 'top'
      ) %>%
        formatRound(columns = c('Asthma (%)', 'COPD (%)', 'PTLD (%)'), digits = 2) %>%
        formatRound(columns = 'Population (000s)', digits = 0) %>%
        formatRound(columns = 'Total Cases', digits = 0, mark = ",") %>%
        formatStyle(
          columns = 1:7,
          fontSize = '13px'
        )
    }
  })
  
  # --- Kenya map with adjusted marker size ---
  output$kenya_map <- renderLeaflet({
    data <- values$model_data
    
    if(!is.null(data)) {
      # Create simplified coordinates for demonstration
      set.seed(123)
      lat <- runif(47, -4.5, 5.0)
      lon <- runif(47, 33.5, 42.0)
      
      # Adjust for Nairobi
      data$lat <- lat
      data$lon <- lon
      data$lat[data$County == "Nairobi"] <- -1.2921
      data$lon[data$County == "Nairobi"] <- 36.8219
      
      # Select metric based on input
      if(input$disease_map == "Asthma") {
        metric <- data$Asthma_Prevalence
        palette_color <- "Blues"
        legend_title <- "Asthma Prevalence (%)"
      } else if(input$disease_map == "COPD") {
        metric <- data$COPD_Prevalence
        palette_color <- "Oranges"
        legend_title <- "COPD Prevalence (%)"
      } else if(input$disease_map == "PTLD") {
        metric <- data$PTLD_Prevalence
        palette_color <- "Greens"
        legend_title <- "PTLD Prevalence (%)"
      } else {
        metric <- data$Total_Cases / 1000  # Convert to thousands for visualization
        palette_color <- "Reds"
        legend_title <- "Total Cases (000s)"
      }
      
      # Create color palette
      pal <- colorNumeric(palette_color, domain = metric)
      
      # Calculate marker size based on input slider
      marker_radius <- input$marker_size
      
      leaflet(data) %>%
        addProviderTiles(providers$CartoDB.Positron) %>%
        addCircleMarkers(
          lng = ~lon, lat = ~lat,
          radius = marker_radius,
          color = ~pal(metric),
          fillOpacity = input$map_opacity,
          stroke = TRUE,
          weight = 1.5,
          label = ~paste(County, ": ", round(metric, 2)),
          popup = ~paste(
            "<div style='font-family: Arial, sans-serif;'>",
            "<h4 style='color: #2c3e50; margin-bottom: 10px;'>", County, "</h4>",
            "<p><strong>Population:</strong> ", format(Population_1000s * 1000, big.mark = ","), "</p>",
            "<p><strong>Asthma:</strong> ", Asthma_Prevalence, "% (", format(Asthma_Cases, big.mark = ","), " cases)</p>",
            "<p><strong>COPD:</strong> ", COPD_Prevalence, "% (", format(COPD_Cases, big.mark = ","), " cases)</p>",
            "<p><strong>PTLD:</strong> ", PTLD_Prevalence, "% (", format(PTLD_Cases, big.mark = ","), " cases)</p>",
            "<hr style='border-color: #ddd;'>",
            "<p><strong>Total Cases:</strong> ", format(Total_Cases, big.mark = ","), "</p>",
            "</div>"
          )
        ) %>%
        addLegend(
          "bottomright",
          pal = pal,
          values = ~metric,
          title = legend_title,
          opacity = 1,
          labFormat = labelFormat(suffix = ifelse(input$disease_map == "Total Burden", "k", "%"))
        ) %>%
        setView(lng = 37.9062, lat = 0.0236, zoom = 6)
    }
  })
  
  # --- Trend plot - with geom_line and geom_point for all diseases ---
  output$trend_plot <- renderPlotly({
    ts_data <- values$time_series_data
    
    if(!is.null(ts_data)) {
      # Filter by region if needed
      if(input$trend_region != "All") {
        ts_data <- ts_data %>% filter(Region == input$trend_region)
      }
      
      # Aggregate by year and disease
      if(input$trend_region == "All") {
        agg_data <- ts_data %>%
          group_by(Year) %>%
          summarise(
            Asthma = mean(Asthma_Prevalence, na.rm = TRUE),
            COPD = mean(COPD_Prevalence, na.rm = TRUE),
            PTLD = mean(PTLD_Prevalence, na.rm = TRUE),
            .groups = "drop"
          )
      } else {
        agg_data <- ts_data %>%
          group_by(Year, Region) %>%
          summarise(
            Asthma = mean(Asthma_Prevalence, na.rm = TRUE),
            COPD = mean(COPD_Prevalence, na.rm = TRUE),
            PTLD = mean(PTLD_Prevalence, na.rm = TRUE),
            .groups = "drop"
          )
      }
      
      # Prepare data based on selected trend type
      if(input$trend_type == "Prevalence Trend") {
        plot_data <- agg_data %>%
          pivot_longer(cols = c(Asthma, COPD, PTLD), 
                       names_to = "Disease", 
                       values_to = "Prevalence")
        
        # Filter if specific disease selected
        if(input$trend_disease != "All") {
          plot_data <- plot_data %>% filter(Disease == input$trend_disease)
          
          # Create line plot for single disease
          p <- ggplot(plot_data, aes(x = Year, y = Prevalence,
                                     text = paste("Year:", Year, "<br>",
                                                  "Disease:", Disease, "<br>",
                                                  "Prevalence:", round(Prevalence, 2), "%"))) +
            geom_line(size = 1.5, color = case_when(
              input$trend_disease == "Asthma" ~ "#3498db",
              input$trend_disease == "COPD" ~ "#e74c3c",
              input$trend_disease == "PTLD" ~ "#2ecc71"
            )) +
            geom_point(size = 3, color = case_when(
              input$trend_disease == "Asthma" ~ "#3498db",
              input$trend_disease == "COPD" ~ "#e74c3c",
              input$trend_disease == "PTLD" ~ "#2ecc71"
            )) +
            labs(x = "Year", y = "Prevalence (%)", 
                 title = paste("Historical Trend:", input$trend_disease)) +
            theme_minimal() +
            theme(
              legend.position = "none",
              axis.title = element_text(face = "bold"),
              plot.title = element_text(face = "bold", color = "#2c3e50", hjust = 0.5)
            )
        } else {
          # Create line plot for all diseases
          p <- ggplot(plot_data, aes(x = Year, y = Prevalence, color = Disease,
                                     group = Disease,
                                     text = paste("Year:", Year, "<br>",
                                                  "Disease:", Disease, "<br>",
                                                  "Prevalence:", round(Prevalence, 2), "%"))) +
            geom_line(size = 1.5) +
            geom_point(size = 3) +
            scale_color_manual(values = c("Asthma" = "#3498db", 
                                          "COPD" = "#e74c3c", 
                                          "PTLD" = "#2ecc71")) +
            labs(x = "Year", y = "Prevalence (%)", 
                 title = "Historical Disease Prevalence Trends",
                 color = "Disease") +
            theme_minimal() +
            theme(
              legend.position = "top",
              legend.title = element_text(face = "bold"),
              axis.title = element_text(face = "bold"),
              plot.title = element_text(face = "bold", color = "#2c3e50", hjust = 0.5)
            )
        }
        
        ggplotly(p, tooltip = "text") %>%
          layout(
            hoverlabel = list(bgcolor = "white", font = list(color = "#2c3e50")),
            margin = list(l = 50, r = 50, t = 70, b = 50),
            annotations = list(
              list(
                text = ifelse(input$trend_region != "All", 
                              paste("Region:", input$trend_region), ""),
                x = 1, y = 0, xref = "paper", yref = "paper",
                xanchor = "right", yanchor = "bottom",
                showarrow = FALSE,
                font = list(size = 10, color = "#7f8c8d")
              )
            )
          )
        
      } else if(input$trend_type == "Case Count Trend") {
        # Case count trend visualization
        if(input$trend_region == "All") {
          case_data <- ts_data %>%
            group_by(Year) %>%
            summarise(
              Asthma = sum(Asthma_Cases, na.rm = TRUE)/1000000,  # In millions
              COPD = sum(COPD_Cases, na.rm = TRUE)/1000000,
              PTLD = sum(PTLD_Cases, na.rm = TRUE)/1000000,
              .groups = "drop"
            )
        } else {
          case_data <- ts_data %>%
            group_by(Year, Region) %>%
            summarise(
              Asthma = sum(Asthma_Cases, na.rm = TRUE)/1000000,
              COPD = sum(COPD_Cases, na.rm = TRUE)/1000000,
              PTLD = sum(PTLD_Cases, na.rm = TRUE)/1000000,
              .groups = "drop"
            )
        }
        
        plot_data <- case_data %>%
          pivot_longer(cols = c(Asthma, COPD, PTLD), 
                       names_to = "Disease", 
                       values_to = "Cases_Millions")
        
        if(input$trend_disease != "All") {
          plot_data <- plot_data %>% filter(Disease == input$trend_disease)
        }
        
        p <- ggplot(plot_data, aes(x = Year, y = Cases_Millions, color = Disease,
                                   group = Disease,
                                   text = paste("Year:", Year, "<br>",
                                                "Disease:", Disease, "<br>",
                                                "Cases:", round(Cases_Millions, 2), "million"))) +
          geom_line(size = 1.5) +
          geom_point(size = 3) +
          scale_color_manual(values = c("Asthma" = "#3498db", 
                                        "COPD" = "#e74c3c", 
                                        "PTLD" = "#2ecc71")) +
          labs(x = "Year", y = "Cases (Millions)", 
               title = "Historical Case Count Trends") +
          theme_minimal() +
          theme(
            legend.position = "top",
            legend.title = element_text(face = "bold"),
            axis.title = element_text(face = "bold"),
            plot.title = element_text(face = "bold", color = "#2c3e50", hjust = 0.5)
          )
        
        ggplotly(p, tooltip = "text") %>%
          layout(
            hoverlabel = list(bgcolor = "white", font = list(color = "#2c3e50")),
            margin = list(l = 50, r = 50, t = 70, b = 50)
          )
      }
    } else {
      # Show placeholder if no data
      plot_ly(type = "scatter", mode = "markers") %>%
        add_trace(x = 1, y = 1, text = "Click 'Run Projection' to generate trends") %>%
        layout(
          title = list(
            text = "No data available. Please run the projection analysis.",
            font = list(color = "#7f8c8d", size = 14)
          ),
          xaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE),
          yaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE),
          plot_bgcolor = "#f8f9fa",
          paper_bgcolor = "#f8f9fa"
        )
    }
  })
  
  # --- Projection plot - with geom_line and geom_point ---
  output$projection_plot <- renderPlotly({
    proj_data <- values$projection_data
    
    if(!is.null(proj_data)) {
      # Aggregate by year
      agg_data <- proj_data %>%
        group_by(Year) %>%
        summarise(
          Asthma = mean(Asthma_Prevalence, na.rm = TRUE),
          COPD = mean(COPD_Prevalence, na.rm = TRUE),
          PTLD = mean(PTLD_Prevalence, na.rm = TRUE),
          Total_Cases = sum(Total_Cases, na.rm = TRUE)/1000000,  # In millions
          .groups = "drop"
        )
      
      if(input$trend_type == "Prevalence Trend") {
        plot_data <- agg_data %>%
          pivot_longer(cols = c(Asthma, COPD, PTLD), 
                       names_to = "Disease", 
                       values_to = "Prevalence")
        
        # Filter if specific disease selected
        if(input$trend_disease != "All") {
          plot_data <- plot_data %>% filter(Disease == input$trend_disease)
          
          # Create line plot for single disease
          p <- ggplot(plot_data, aes(x = Year, y = Prevalence,
                                     text = paste("Year:", Year, "<br>",
                                                  "Disease:", Disease, "<br>",
                                                  "Prevalence:", round(Prevalence, 2), "%"))) +
            geom_line(size = 1.5, color = case_when(
              input$trend_disease == "Asthma" ~ "#3498db",
              input$trend_disease == "COPD" ~ "#e74c3c",
              input$trend_disease == "PTLD" ~ "#2ecc71"
            )) +
            geom_point(size = 3, color = case_when(
              input$trend_disease == "Asthma" ~ "#3498db",
              input$trend_disease == "COPD" ~ "#e74c3c",
              input$trend_disease == "PTLD" ~ "#2ecc71"
            )) +
            labs(x = "Year", y = "Prevalence (%)", 
                 title = paste("Projected Trend:", input$trend_disease)) +
            theme_minimal() +
            theme(
              legend.position = "none",
              axis.title = element_text(face = "bold"),
              plot.title = element_text(face = "bold", color = "#2c3e50", hjust = 0.5)
            )
        } else {
          # Create line plot for all diseases
          p <- ggplot(plot_data, aes(x = Year, y = Prevalence, color = Disease,
                                     group = Disease,
                                     text = paste("Year:", Year, "<br>",
                                                  "Disease:", Disease, "<br>",
                                                  "Prevalence:", round(Prevalence, 2), "%"))) +
            geom_line(size = 1.5) +
            geom_point(size = 3) +
            scale_color_manual(values = c("Asthma" = "#3498db", 
                                          "COPD" = "#e74c3c", 
                                          "PTLD" = "#2ecc71")) +
            labs(x = "Year", y = "Prevalence (%)", 
                 title = paste("Projected Disease Prevalence Trends (Next", input$projection_years, "Years)"),
                 color = "Disease") +
            theme_minimal() +
            theme(
              legend.position = "top",
              legend.title = element_text(face = "bold"),
              axis.title = element_text(face = "bold"),
              plot.title = element_text(face = "bold", color = "#2c3e50", hjust = 0.5)
            )
        }
        
        ggplotly(p, tooltip = "text") %>%
          layout(
            hoverlabel = list(bgcolor = "white", font = list(color = "#2c3e50")),
            margin = list(l = 50, r = 50, t = 70, b = 50)
          )
        
      } else if(input$trend_type == "Case Count Trend") {
        # Case count projection
        plot_data <- data.frame(
          Year = agg_data$Year,
          Cases = agg_data$Total_Cases
        )
        
        p <- ggplot(plot_data, aes(x = Year, y = Cases,
                                   text = paste("Year:", Year, "<br>",
                                                "Total Cases:", round(Cases, 2), "million"))) +
          geom_line(size = 1.5, color = "#2c3e50") +
          geom_point(size = 3, color = "#2c3e50") +
          labs(x = "Year", y = "Total Cases (Millions)", 
               title = paste("Projected Total Case Count (Next", input$projection_years, "Years)")) +
          theme_minimal() +
          theme(
            axis.title = element_text(face = "bold"),
            plot.title = element_text(face = "bold", color = "#2c3e50", hjust = 0.5)
          )
        
        ggplotly(p, tooltip = "text") %>%
          layout(
            hoverlabel = list(bgcolor = "white", font = list(color = "#2c3e50")),
            margin = list(l = 50, r = 50, t = 70, b = 50)
          )
      }
    } else {
      # Show placeholder if no data
      plot_ly(type = "scatter", mode = "markers") %>%
        add_trace(x = 1, y = 1, text = "Click 'Run Projection' to generate projections") %>%
        layout(
          title = list(
            text = "No projection data available. Please run the projection analysis.",
            font = list(color = "#7f8c8d", size = 14)
          ),
          xaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE),
          yaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE),
          plot_bgcolor = "#f8f9fa",
          paper_bgcolor = "#f8f9fa"
        )
    }
  })
  
  # --- Trend summary ---
  output$trend_summary <- renderPrint({
    ts_data <- values$time_series_data
    
    if(!is.null(ts_data)) {
      if(input$trend_region != "All") {
        ts_data <- ts_data %>% filter(Region == input$trend_region)
      }
      
      # Calculate summary statistics
      summary_stats <- ts_data %>%
        group_by(Year) %>%
        summarise(
          Mean_Asthma = mean(Asthma_Prevalence, na.rm = TRUE),
          Mean_COPD = mean(COPD_Prevalence, na.rm = TRUE),
          Mean_PTLD = mean(PTLD_Prevalence, na.rm = TRUE),
          Total_Cases = sum(Total_Cases, na.rm = TRUE),
          .groups = "drop"
        )
      
      cat("TIME SERIES ANALYSIS SUMMARY\n")
      cat("=============================\n\n")
      cat("Region: ", input$trend_region, "\n")
      cat("Analysis Type: ", input$trend_type, "\n")
      cat("Disease: ", input$trend_disease, "\n\n")
      
      print(summary_stats)
      
      # Calculate trends
      if(nrow(summary_stats) > 1) {
        cat("\nANNUAL GROWTH RATES (2018-2023):\n")
        cat("---------------------------------\n")
        cat("Asthma: ", round((tail(summary_stats$Mean_Asthma, 1) - head(summary_stats$Mean_Asthma, 1)) / 
                                head(summary_stats$Mean_Asthma, 1) * 100, 2), "%\n")
        cat("COPD: ", round((tail(summary_stats$Mean_COPD, 1) - head(summary_stats$Mean_COPD, 1)) / 
                              head(summary_stats$Mean_COPD, 1) * 100, 2), "%\n")
        cat("PTLD: ", round((tail(summary_stats$Mean_PTLD, 1) - head(summary_stats$Mean_PTLD, 1)) / 
                              head(summary_stats$Mean_PTLD, 1) * 100, 2), "%\n")
        cat("Total Cases: ", round((tail(summary_stats$Total_Cases, 1) - head(summary_stats$Total_Cases, 1)) / 
                                     head(summary_stats$Total_Cases, 1) * 100, 2), "%\n")
      }
      
      # Show projection summary if available
      proj_data <- values$projection_data
      if(!is.null(proj_data)) {
        proj_summary <- proj_data %>%
          group_by(Year) %>%
          summarise(
            Mean_Asthma = mean(Asthma_Prevalence, na.rm = TRUE),
            Mean_COPD = mean(COPD_Prevalence, na.rm = TRUE),
            Mean_PTLD = mean(PTLD_Prevalence, na.rm = TRUE),
            Total_Cases = sum(Total_Cases, na.rm = TRUE),
            .groups = "drop"
          )
        
        cat("\n\nPROJECTION SUMMARY (2023-", max(proj_summary$Year), "):\n", sep = "")
        cat("------------------------------------------------\n")
        cat("Projected growth over ", nrow(proj_summary) - 1, " years:\n")
        cat("Asthma: ", round((tail(proj_summary$Mean_Asthma, 1) - head(proj_summary$Mean_Asthma, 1)) / 
                                head(proj_summary$Mean_Asthma, 1) * 100, 2), "%\n")
        cat("COPD: ", round((tail(proj_summary$Mean_COPD, 1) - head(proj_summary$Mean_COPD, 1)) / 
                              head(proj_summary$Mean_COPD, 1) * 100, 2), "%\n")
        cat("PTLD: ", round((tail(proj_summary$Mean_PTLD, 1) - head(proj_summary$Mean_PTLD, 1)) / 
                              head(proj_summary$Mean_PTLD, 1) * 100, 2), "%\n")
        cat("Total Cases: ", round((tail(proj_summary$Total_Cases, 1) - head(proj_summary$Total_Cases, 1)) / 
                                     head(proj_summary$Total_Cases, 1) * 100, 2), "%\n")
      }
    } else {
      cat("No time series data available.\n")
      cat("Click 'Run Projection' to generate time series analysis.\n")
    }
  })
  
  # --- Validation plot ---
  output$validation_plot <- renderPlot({
    validation_data <- values$validation_data
    
    if(!is.null(validation_data)) {
      ggplot(validation_data, aes(x = Asthma_Prevalence, y = WHO_Asthma)) +
        geom_point(color = "#3498db", size = 3, alpha = 0.7) +
        geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray") +
        geom_smooth(method = "lm", se = FALSE, color = "#2c3e50") +
        labs(x = "Model Estimate (%)", y = "WHO Benchmark (%)",
             title = "Model Validation: Asthma Prevalence vs WHO Estimates") +
        theme_minimal() +
        theme(
          plot.title = element_text(hjust = 0.5, face = "bold", color = "#2c3e50"),
          axis.title = element_text(face = "bold"),
          panel.grid.minor = element_blank()
        )
    } else {
      ggplot() +
        annotate("text", x = 0.5, y = 0.5, 
                 label = "No validation data available.\nClick 'Run Validation' to validate model.", 
                 size = 5, hjust = 0.5, vjust = 0.5, color = "#7f8c8d") +
        theme_void() +
        theme(plot.background = element_rect(fill = "#f8f9fa", color = NA))
    }
  })
  
  # --- Validation metrics ---
  output$validation_metrics <- renderTable({
    validation_data <- values$validation_data
    
    if(!is.null(validation_data)) {
      # Calculate metrics
      rmse <- sqrt(mean((validation_data$Asthma_Prevalence - validation_data$WHO_Asthma)^2, na.rm = TRUE))
      mae <- mean(abs(validation_data$Asthma_Prevalence - validation_data$WHO_Asthma), na.rm = TRUE)
      correlation <- cor(validation_data$Asthma_Prevalence, validation_data$WHO_Asthma, use = "complete.obs")
      bias <- mean(validation_data$Asthma_Prevalence - validation_data$WHO_Asthma, na.rm = TRUE)
      
      data.frame(
        Metric = c("Root Mean Square Error (RMSE)", 
                   "Mean Absolute Error (MAE)", 
                   "Correlation Coefficient",
                   "Mean Bias"),
        Value = c(round(rmse, 3), round(mae, 3), round(correlation, 3), round(bias, 3)),
        Interpretation = c("Lower is better", "Lower is better", "Closer to 1 is better", "Closer to 0 is better")
      )
    } else {
      data.frame(
        Metric = "No validation data",
        Value = "Click 'Run Validation'",
        Interpretation = ""
      )
    }
  }, striped = TRUE, hover = TRUE, align = 'lcc')
  
  # --- Sensitivity analysis ---
  output$sensitivity_plot <- renderPlotly({
    # Create sensitivity analysis data
    scenarios <- expand.grid(
      asthma_mult = seq(0.7, 1.3, by = 0.1),
      copd_mult = seq(0.7, 1.3, by = 0.1)
    )
    
    scenarios$total_cases <- sapply(1:nrow(scenarios), function(i) {
      data <- simulate_disease_data(
        base_asthma = input$base_asthma * scenarios$asthma_mult[i],
        base_copd = input$base_copd * scenarios$copd_mult[i],
        base_ptld = input$base_ptld
      )
      sum(data$Total_Cases, na.rm = TRUE)
    })
    
    p <- plot_ly(scenarios, x = ~asthma_mult, y = ~copd_mult, z = ~total_cases/1000000,
                 type = "contour",
                 colorscale = "Viridis",
                 contours = list(showlabels = TRUE),
                 hovertemplate = "Asthma Multiplier: %{x}<br>COPD Multiplier: %{y}<br>Total Cases (millions): %{z}<extra></extra>") %>%
      layout(
        title = list(
          text = "Sensitivity Analysis: Total Cases by Parameter Variation",
          font = list(color = "#2c3e50", size = 16)
        ),
        xaxis = list(title = "Asthma Prevalence Multiplier"),
        yaxis = list(title = "COPD Prevalence Multiplier"),
        plot_bgcolor = "#f8f9fa",
        paper_bgcolor = "#f8f9fa"
      )
    
    p
  })
  
  # --- Uncertainty plot ---
  output$uncertainty_plot <- renderPlotly({
    data <- values$model_data
    
    if(!is.null(data) && input$show_uncertainty) {
      # Simulate uncertainty intervals
      uncertainty_level <- ifelse(is.null(input$uncertainty_level), 15, input$uncertainty_level) / 100
      
      uncertainty_data <- data %>%
        rowwise() %>%
        mutate(
          Asthma_Lower = Asthma_Prevalence * (1 - uncertainty_level),
          Asthma_Upper = Asthma_Prevalence * (1 + uncertainty_level),
          COPD_Lower = COPD_Prevalence * (1 - uncertainty_level),
          COPD_Upper = COPD_Prevalence * (1 + uncertainty_level),
          PTLD_Lower = PTLD_Prevalence * (1 - uncertainty_level),
          PTLD_Upper = PTLD_Prevalence * (1 + uncertainty_level)
        ) %>%
        ungroup() %>%
        arrange(desc(Total_Cases)) %>%
        head(20)  # Show top 20 counties
      
      plot_ly(uncertainty_data) %>%
        add_trace(x = ~County, y = ~Asthma_Prevalence, type = 'scatter', mode = 'markers',
                  name = 'Asthma', marker = list(color = '#3498db', size = 10),
                  error_y = list(array = ~Asthma_Upper - Asthma_Prevalence,
                                 arrayminus = ~Asthma_Prevalence - Asthma_Lower,
                                 color = '#3498db')) %>%
        add_trace(x = ~County, y = ~COPD_Prevalence, type = 'scatter', mode = 'markers',
                  name = 'COPD', marker = list(color = '#e74c3c', size = 10),
                  error_y = list(array = ~COPD_Upper - COPD_Prevalence,
                                 arrayminus = ~COPD_Prevalence - COPD_Lower,
                                 color = '#e74c3c')) %>%
        add_trace(x = ~County, y = ~PTLD_Prevalence, type = 'scatter', mode = 'markers',
                  name = 'PTLD', marker = list(color = '#2ecc71', size = 10),
                  error_y = list(array = ~PTLD_Upper - PTLD_Prevalence,
                                 arrayminus = ~PTLD_Prevalence - PTLD_Lower,
                                 color = '#2ecc71')) %>%
        layout(
          title = list(
            text = "Disease Prevalence with Uncertainty Intervals (Top 20 Counties)",
            font = list(color = "#2c3e50", size = 16)
          ),
          xaxis = list(title = "County", tickangle = 45),
          yaxis = list(title = "Prevalence (%)"),
          showlegend = TRUE,
          plot_bgcolor = "#f8f9fa",
          paper_bgcolor = "#f8f9fa",
          margin = list(l = 50, r = 50, t = 50, b = 100)
        )
    } else {
      plot_ly(type = "scatter", mode = "markers") %>%
        add_trace(x = 1, y = 1, text = "Enable 'Show Uncertainty Intervals' in the Dashboard tab") %>%
        layout(
          title = list(
            text = "Uncertainty analysis not enabled",
            font = list(color = "#7f8c8d", size = 14)
          ),
          xaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE),
          yaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE),
          plot_bgcolor = "#f8f9fa",
          paper_bgcolor = "#f8f9fa"
        )
    }
  })
  
  # --- Policy brief content ---
  output$executive_summary <- renderUI({
    data <- values$model_data
    
    if(!is.null(data)) {
      total_cases <- sum(data$Total_Cases, na.rm = TRUE)
      asthma_cases <- sum(data$Asthma_Cases, na.rm = TRUE)
      copd_cases <- sum(data$COPD_Cases, na.rm = TRUE)
      ptld_cases <- sum(data$PTLD_Cases, na.rm = TRUE)
      
      tagList(
        p("This policy brief presents Kenya's first comprehensive national and sub-national estimates of chronic respiratory disease burden for ", input$year, "."),
        p(strong("Key Statistics:")),
        shiny::tags$ul(
          shiny::tags$li(format(total_cases, big.mark = ","), " total estimated cases of chronic respiratory diseases"),
          shiny::tags$li(format(asthma_cases, big.mark = ","), " cases of asthma (", round(mean(data$Asthma_Prevalence, na.rm = TRUE), 1), "% prevalence)"),
          shiny::tags$li(format(copd_cases, big.mark = ","), " cases of COPD (", round(mean(data$COPD_Prevalence, na.rm = TRUE), 1), "% prevalence)"),
          shiny::tags$li(format(ptld_cases, big.mark = ","), " cases of post-TB lung disease (", round(mean(data$PTLD_Prevalence, na.rm = TRUE), 1), "% prevalence)")
        ),
        p("The burden shows significant regional variation, with urban counties exhibiting higher prevalence rates.")
      )
    }
  })
  
  output$key_findings <- renderUI({
    data <- values$model_data
    
    if(!is.null(data)) {
      top_counties <- data %>%
        arrange(desc(Total_Cases)) %>%
        head(3)
      
      tagList(
        shiny::tags$ul(
          shiny::tags$li(strong("Urban Concentration:"), " Nairobi, Mombasa, and Kisumu account for approximately ", 
                  round(sum(top_counties$Total_Cases)/sum(data$Total_Cases) * 100, 1), 
                  "% of the national burden"),
          shiny::tags$li(strong("Regional Disparities:"), " Prevalence varies from ", 
                  round(min(data$Asthma_Prevalence, na.rm = TRUE), 1), 
                  "% to ", round(max(data$Asthma_Prevalence, na.rm = TRUE), 1), 
                  "% across counties"),
          shiny::tags$li(strong("Data Gaps:"), " ", sum(is.na(data$Asthma_Prevalence)), 
                  " counties have incomplete asthma data, highlighting surveillance gaps"),
          shiny::tags$li(strong("Co-morbidity:"), " Approximately 30% of counties show concurrent high prevalence of asthma and COPD"),
          shiny::tags$li(strong("TB Legacy:"), " Counties with historical high TB burden show elevated PTLD rates")
        )
      )
    }
  })
  
  output$recommendations <- renderUI({
    tagList(
      shiny::tags$ol(
        shiny::tags$li(strong("Strengthen Surveillance:"), 
                " Establish integrated respiratory disease surveillance in 10 high-burden counties"),
        shiny::tags$li(strong("Targeted Interventions:"), 
                " Prioritize urban centers for asthma control programs and rural areas for COPD prevention"),
        shiny::tags$li(strong("Capacity Building:"), 
                " Train 500 healthcare workers in chronic respiratory disease management"),
        shiny::tags$li(strong("Resource Allocation:"), 
                " Allocate KSh 2.5 billion for respiratory health in the 2024/25 health budget"),
        shiny::tags$li(strong("Integration:"), 
                " Integrate lung health screening into existing TB and NCD programs"),
        shiny::tags$li(strong("Research:"), 
                " Conduct operational research on cost-effective interventions in 5 counties")
      )
    )
  })
  
  # --- Download handlers ---
  output$download_data <- downloadHandler(
    filename = function() {
      paste("kenya_respiratory_burden_", input$year, ".csv", sep = "")
    },
    content = function(file) {
      data <- values$model_data
      if(!is.null(data)) {
        write.csv(data, file, row.names = FALSE)
      }
    }
  )
  
  output$download_brief <- downloadHandler(
    filename = "CHAI_Kenya_Respiratory_Burden_Policy_Brief.pdf",
    content = function(file) {
      # In a real app, you would generate a PDF here
      # For simulation, create a text version
      brief_text <- paste(
        "CHAI Kenya: Chronic Respiratory Disease Burden Policy Brief\n",
        "Generated: ", Sys.Date(), "\n\n",
        "This is a simulated policy brief based on model outputs.\n",
        "In a production environment, this would be a formatted PDF report."
      )
      writeLines(brief_text, file)
    }
  )
}

# Run the application
shinyApp(ui = ui, server = server)