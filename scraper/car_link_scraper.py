from selenium import webdriver
import chromedriver_autoinstaller
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
import json
import time

chromedriver_autoinstaller.install()
driver = webdriver.Chrome()
car_link_set = set()

print("Görev başlatıldı")
#pip install selenium chromedriver_autoinstaller

BRANDS = [
    "audi", "bmw", "chevrolet", "citroen", "dacia", "fiat", "ford", "honda",
    "hyundai", "kia", "mercedes-benz", "nissan", "opel", "peugeot", "renault",
    "seat", "skoda", "tofas", "toyota", "volkswagen", "volvo",
]






for model in BRANDS:

    starting_time = time.time()

    print(f"Model {model} için tarama başladı...")
    for i in range(1,51): #1,51 - 50 sayfa değerlendirilicek

        try:
            url = f"https://www.arabam.com/ikinci-el/otomobil/{model}?take=50&page={i}"
            driver.get(url)

            
            table_element = driver.find_element(By.XPATH,"//table[@id='main-listing']")

            car_list = WebDriverWait(driver, 5).until(
                        EC.presence_of_all_elements_located((By.CSS_SELECTOR, 'tr'))
            )

            for car_item in car_list:
                try:
                    car_link  = car_item.find_element(By.TAG_NAME,'a').get_attribute('href')
                    car_link_set.add(car_link)
                except:
                    print("Tag a bulunamadı maalesef")    

        except:
            print("Model sayfası alınırken sorun oluştu.")
        
        time.sleep(10) 

        finish_time = time.time()

        print(f"Model {model} için harcanan süre {finish_time - starting_time}s")



    filename = f"car_{model}_links.json"

    car_link_arr = list(car_link_set)

    with open(filename,'w',encoding="utf-8") as file:
        json.dump(car_link_arr,file,ensure_ascii=False, indent=4)
        
    car_link_arr = []
    car_link_set = set()



driver.quit()
