# from agent.tools import employee_attrition_prediction

# features = {
#     "Department": "Sales",
#     "JobRole": "Sales Representative",
#     "OverTime": "Yes",
#     "Age": 26,
#     "MonthlyIncome": 2500,
#     "JobSatisfaction": 1,
#     "WorkLifeBalance": 2,
#     "YearsAtCompany": 1,
#     "YearsSinceLastPromotion": 0,
#     "DistanceFromHome": 20,
# }

# result = employee_attrition_prediction.invoke({"features": features})

# print(result)

from agent.tools import hr_retention_search

result = hr_retention_search.invoke({
    "query": "What factors contribute to employee turnover?"
})

print(result)